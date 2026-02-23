"""Windows game window management and capture."""

from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional, Tuple

from PIL import Image, ImageStat

try:
    from PIL import ImageGrab
except Exception:  # pragma: no cover - platform dependent
    ImageGrab = None

try:
    import win32con
    import win32gui
    import win32ui
except Exception:  # pragma: no cover - platform dependent
    win32con = None
    win32gui = None
    win32ui = None

WindowRect = Tuple[int, int, int, int]


class WindowManager:
    """Finds, captures, and monitors the game window."""

    def __init__(self, config: dict) -> None:
        window_cfg = config["window"]
        self.window_name: str = window_cfg["game_window_name"]
        self.target_ratio: float = float(window_cfg["target_aspect_ratio"])
        self.base_width: int = int(window_cfg["base_width"])
        self.base_height: int = int(window_cfg["base_height"])
        self.monitor_interval: float = float(window_cfg["monitor_interval"])
        self.aspect_tolerance: float = float(window_cfg.get("aspect_tolerance", 0.05))
        self.allow_partial_title_match: bool = bool(window_cfg.get("allow_partial_title_match", True))
        self.strict_aspect_ratio: bool = bool(window_cfg.get("strict_aspect_ratio", True))
        self.enforce_before_capture: bool = bool(window_cfg.get("enforce_before_capture", True))
        self.allow_minimized_capture: bool = bool(window_cfg.get("allow_minimized_capture", False))
        self.capture_mode: str = str(window_cfg.get("capture_mode", "auto")).strip().lower()
        if self.capture_mode not in {"auto", "window", "screen"}:
            self.capture_mode = "auto"
        self.capture_coordinate_space: str = str(
            window_cfg.get("capture_coordinate_space", "client")
        ).strip().lower()
        if self.capture_coordinate_space not in {"window", "client"}:
            self.capture_coordinate_space = "client"
        self.aspect_resize_basis: str = str(window_cfg.get("aspect_resize_basis", "auto")).strip().lower()
        if self.aspect_resize_basis not in {"auto", "width", "height"}:
            self.aspect_resize_basis = "auto"
        self.aspect_ratio_measure_space: str = str(
            window_cfg.get("aspect_ratio_measure_space", self.capture_coordinate_space)
        ).strip().lower()
        if self.aspect_ratio_measure_space not in {"window", "client"}:
            self.aspect_ratio_measure_space = self.capture_coordinate_space
        self.capture_backend_log_interval: float = float(window_cfg.get("capture_backend_log_interval", 2.0))
        self.auto_screen_cooldown: float = max(0.0, float(window_cfg.get("auto_screen_cooldown", 2.0)))
        self.min_capture_width: int = max(0, int(window_cfg.get("min_capture_width", 800)))
        self.min_capture_height: int = max(0, int(window_cfg.get("min_capture_height", 450)))
        self.min_capture_warn_interval: float = max(
            0.0,
            float(window_cfg.get("min_capture_warn_interval", 6.0)),
        )

        self.hwnd: Optional[int] = None
        self.current_scale: float = 1.0
        self.monitoring: bool = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._last_window_size: Optional[Tuple[int, int]] = None
        self._window_lock = threading.RLock()
        self._last_capture_backend: Optional[str] = None
        self._last_capture_backend_log_ts: float = 0.0
        self._auto_screen_until_ts: float = 0.0
        self._last_small_capture_warn_ts: float = 0.0

        self.logger = logging.getLogger(__name__)

    def _ensure_windows_api(self) -> None:
        if win32gui is None or win32ui is None or win32con is None:
            raise RuntimeError("pywin32 不可用：窗口管理模块需要在 Windows 环境运行")

    def list_visible_windows(self) -> List[Tuple[int, str]]:
        """List visible top-level windows (hwnd, title)."""
        self._ensure_windows_api()
        windows: List[Tuple[int, str]] = []

        def _enum(hwnd: int, _ctx) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd)
            if title:
                windows.append((hwnd, title))

        win32gui.EnumWindows(_enum, None)
        return windows

    def _window_area(self, hwnd: int) -> int:
        """Best-effort window area for candidate ranking."""
        try:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            return max(int(right - left), 0) * max(int(bottom - top), 0)
        except Exception:
            return 0

    def _select_best_window(self, windows: List[Tuple[int, str]]) -> Optional[int]:
        """Select largest non-minimized visible window from candidates."""
        ranked: List[Tuple[int, int]] = []
        for hwnd, _title in windows:
            if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd):
                continue
            if not self.allow_minimized_capture and win32gui.IsIconic(hwnd):
                continue
            area = self._window_area(hwnd)
            if area <= 0:
                continue
            ranked.append((area, hwnd))
        if not ranked:
            return None
        ranked.sort(reverse=True)
        return ranked[0][1]

    def find_window(self) -> bool:
        """Find target game window by exact title, then optional partial title."""
        self._ensure_windows_api()
        visible_windows = self.list_visible_windows()

        exact_matches = [(hwnd, title) for hwnd, title in visible_windows if title == self.window_name]
        best_exact = self._select_best_window(exact_matches)
        if best_exact:
            self.hwnd = best_exact
            self.logger.info("找到游戏窗口(精确): %s", self.window_name)
            return True

        if self.allow_partial_title_match:
            query = self.window_name.lower()
            partial_matches = [
                (candidate_hwnd, title)
                for candidate_hwnd, title in visible_windows
                if query in title.lower()
            ]
            best_partial = self._select_best_window(partial_matches)
            if best_partial:
                self.hwnd = best_partial
                chosen_title = next(
                    (title for hwnd, title in partial_matches if hwnd == best_partial),
                    self.window_name,
                )
                self.logger.info("找到游戏窗口(模糊): %s", chosen_title)
                return True

        hwnd = win32gui.FindWindow(None, self.window_name)
        if hwnd:
            if self.allow_minimized_capture or not win32gui.IsIconic(hwnd):
                self.hwnd = hwnd
                self.logger.info("找到游戏窗口(回退): %s", self.window_name)
                return True

        self.hwnd = None
        self.logger.error("未找到窗口: %s", self.window_name)
        return False

    def is_window_ready(self) -> bool:
        """Return whether current window handle is valid and visible."""
        if not self.hwnd:
            return False
        self._ensure_windows_api()
        try:
            if not (win32gui.IsWindow(self.hwnd) and win32gui.IsWindowVisible(self.hwnd)):
                return False
            if not self.allow_minimized_capture and win32gui.IsIconic(self.hwnd):
                return False
            return True
        except Exception:
            return False

    def get_window_rect(self) -> WindowRect:
        """Get current window rect (left, top, right, bottom)."""
        if not self.hwnd:
            raise RuntimeError("窗口未初始化")
        self._ensure_windows_api()
        rect = win32gui.GetWindowRect(self.hwnd)
        return int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])

    def _get_client_rect_screen(self) -> Optional[WindowRect]:
        """Best-effort client rect in absolute screen coordinates."""
        if not self.hwnd:
            return None
        self._ensure_windows_api()
        try:
            cx1, cy1, cx2, cy2 = win32gui.GetClientRect(self.hwnd)
            if int(cx2) <= int(cx1) or int(cy2) <= int(cy1):
                return None
            left_top = win32gui.ClientToScreen(self.hwnd, (int(cx1), int(cy1)))
            right_bottom = win32gui.ClientToScreen(self.hwnd, (int(cx2), int(cy2)))
            left = int(left_top[0])
            top = int(left_top[1])
            right = int(right_bottom[0])
            bottom = int(right_bottom[1])
            if right <= left or bottom <= top:
                return None
            return left, top, right, bottom
        except Exception:
            return None

    def get_client_rect(self) -> WindowRect:
        """Get client-area rect in absolute screen coordinates."""
        if not self.hwnd:
            raise RuntimeError("窗口未初始化")
        rect = self._get_client_rect_screen()
        if rect is None:
            return self.get_window_rect()
        return rect

    @staticmethod
    def _crop_to_rect(
        image: Image.Image,
        source_rect: WindowRect,
        target_rect: WindowRect,
    ) -> Image.Image:
        """Crop *image* from source_rect into target_rect if valid."""
        sx1, sy1, sx2, sy2 = [int(v) for v in source_rect]
        tx1, ty1, tx2, ty2 = [int(v) for v in target_rect]
        if tx1 <= sx1 and ty1 <= sy1 and tx2 >= sx2 and ty2 >= sy2:
            return image
        if tx1 == sx1 and ty1 == sy1 and tx2 == sx2 and ty2 == sy2:
            return image

        left = max(tx1, sx1)
        top = max(ty1, sy1)
        right = min(tx2, sx2)
        bottom = min(ty2, sy2)
        if right <= left or bottom <= top:
            return image

        crop_x1 = max(0, left - sx1)
        crop_y1 = max(0, top - sy1)
        crop_x2 = min(image.size[0], right - sx1)
        crop_y2 = min(image.size[1], bottom - sy1)
        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return image
        return image.crop((crop_x1, crop_y1, crop_x2, crop_y2))

    def _resolve_capture_rect(self, window_rect: WindowRect) -> WindowRect:
        """Resolve effective capture rect according to coordinate-space mode."""
        if self.capture_coordinate_space != "client":
            return window_rect
        client_rect = self._get_client_rect_screen()
        if client_rect is None:
            return window_rect
        return client_rect

    def _warn_if_capture_too_small(self, width: int, height: int) -> None:
        """Emit throttled warning when capture area is too small for robust OCR."""
        min_w = int(getattr(self, "min_capture_width", 0))
        min_h = int(getattr(self, "min_capture_height", 0))
        if min_w <= 0 and min_h <= 0:
            return
        too_narrow = min_w > 0 and int(width) < min_w
        too_short = min_h > 0 and int(height) < min_h
        if not (too_narrow or too_short):
            return

        now = time.time()
        if (now - self._last_small_capture_warn_ts) < self.min_capture_warn_interval:
            return
        self._last_small_capture_warn_ts = now
        region_label = "客户区" if self.capture_coordinate_space == "client" else "窗口区"
        self.logger.warning(
            "%s尺寸过小: %dx%d，建议至少 %dx%d（窗口过小会显著降低识别稳定性）",
            region_label,
            int(width),
            int(height),
            max(min_w, 0),
            max(min_h, 0),
        )

    @staticmethod
    def _is_nearly_black(image: Image.Image) -> bool:
        """Detect empty/near-black frames that often indicate capture failure."""
        if image.getbbox() is None:
            return True
        mean_luma = ImageStat.Stat(image.convert("L")).mean[0]
        return mean_luma < 2.0

    def _capture_with_window_dc(self, width: int, height: int) -> Image.Image:
        """Capture via BitBlt from the target window DC."""
        hwnd_dc = win32gui.GetWindowDC(self.hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        save_bitmap = win32ui.CreateBitmap()

        try:
            save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(save_bitmap)
            save_dc.BitBlt((0, 0), (width, height), mfc_dc, (0, 0), win32con.SRCCOPY)

            bmp_info = save_bitmap.GetInfo()
            bmp_str = save_bitmap.GetBitmapBits(True)
            return Image.frombuffer(
                "RGB",
                (bmp_info["bmWidth"], bmp_info["bmHeight"]),
                bmp_str,
                "raw",
                "BGRX",
                0,
                1,
            )
        finally:
            try:
                win32gui.DeleteObject(save_bitmap.GetHandle())
            except Exception:
                pass
            try:
                save_dc.DeleteDC()
            except Exception:
                pass
            try:
                mfc_dc.DeleteDC()
            except Exception:
                pass
            try:
                win32gui.ReleaseDC(self.hwnd, hwnd_dc)
            except Exception:
                pass

    def _capture_with_print_window(self, width: int, height: int) -> Optional[Image.Image]:
        """Capture via PrintWindow for GPU-rendered windows."""
        hwnd_dc = win32gui.GetWindowDC(self.hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        save_bitmap = win32ui.CreateBitmap()

        try:
            save_bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
            save_dc.SelectObject(save_bitmap)

            pw_render_full = getattr(win32con, "PW_RENDERFULLCONTENT", 0x00000002)
            ok = bool(win32gui.PrintWindow(self.hwnd, save_dc.GetSafeHdc(), pw_render_full))
            if not ok:
                ok = bool(win32gui.PrintWindow(self.hwnd, save_dc.GetSafeHdc(), 0))
            if not ok:
                return None

            bmp_info = save_bitmap.GetInfo()
            bmp_str = save_bitmap.GetBitmapBits(True)
            return Image.frombuffer(
                "RGB",
                (bmp_info["bmWidth"], bmp_info["bmHeight"]),
                bmp_str,
                "raw",
                "BGRX",
                0,
                1,
            )
        except Exception:
            return None
        finally:
            try:
                win32gui.DeleteObject(save_bitmap.GetHandle())
            except Exception:
                pass
            try:
                save_dc.DeleteDC()
            except Exception:
                pass
            try:
                mfc_dc.DeleteDC()
            except Exception:
                pass
            try:
                win32gui.ReleaseDC(self.hwnd, hwnd_dc)
            except Exception:
                pass

    def _capture_with_screen_grab(self, rect: WindowRect) -> Optional[Image.Image]:
        """Capture by screen bbox as a final fallback."""
        if ImageGrab is None:
            return None
        left, top, right, bottom = rect
        bbox = (left, top, right, bottom)
        try:
            image = ImageGrab.grab(bbox=bbox)
        except TypeError:
            # Older Pillow versions may not support certain kwargs.
            image = ImageGrab.grab(bbox=bbox)
        except Exception:
            return None
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def capture_window(self) -> Image.Image:
        """Capture the game window as a PIL image."""
        self._ensure_windows_api()

        if not self.is_window_ready():
            raise RuntimeError("窗口未准备就绪（可能最小化或不可见）")

        with self._window_lock:
            if self.strict_aspect_ratio and self.enforce_before_capture:
                self.enforce_aspect_ratio()

            window_rect = self.get_window_rect()
            capture_rect = self._resolve_capture_rect(window_rect)
            left, top, right, bottom = capture_rect
            capture_width = max(right - left, 1)
            capture_height = max(bottom - top, 1)
            self._last_window_size = (capture_width, capture_height)
            self._warn_if_capture_too_small(capture_width, capture_height)

            if self.capture_mode == "screen":
                image = self._capture_with_screen_grab(capture_rect)
                if image is None:
                    raise RuntimeError("屏幕抓取失败（ImageGrab不可用）")
                self._record_capture_backend("screen")
                return image

            if self.capture_mode == "window":
                win_left, win_top, win_right, win_bottom = window_rect
                window_width = max(win_right - win_left, 1)
                window_height = max(win_bottom - win_top, 1)
                image = self._capture_with_window_dc(window_width, window_height)
                image = self._crop_to_rect(
                    image=image,
                    source_rect=window_rect,
                    target_rect=capture_rect,
                )
                self._record_capture_backend("window")
                return image

            # auto mode: window DC -> PrintWindow -> screen grab
            now = time.time()
            if now < self._auto_screen_until_ts:
                screen_image = self._capture_with_screen_grab(capture_rect)
                if screen_image is not None and not self._is_nearly_black(screen_image):
                    self._record_capture_backend("screen")
                    return screen_image

            win_left, win_top, win_right, win_bottom = window_rect
            window_width = max(win_right - win_left, 1)
            window_height = max(win_bottom - win_top, 1)
            image = self._capture_with_window_dc(window_width, window_height)
            image = self._crop_to_rect(
                image=image,
                source_rect=window_rect,
                target_rect=capture_rect,
            )
            if not self._is_nearly_black(image):
                self._record_capture_backend("window")
                return image

            print_window_image = self._capture_with_print_window(window_width, window_height)
            if print_window_image is not None:
                print_window_image = self._crop_to_rect(
                    image=print_window_image,
                    source_rect=window_rect,
                    target_rect=capture_rect,
                )
            if print_window_image is not None and not self._is_nearly_black(print_window_image):
                self._record_capture_backend("print_window")
                return print_window_image

            screen_image = self._capture_with_screen_grab(capture_rect)
            if screen_image is not None and not self._is_nearly_black(screen_image):
                self._auto_screen_until_ts = time.time() + self.auto_screen_cooldown
                self._record_capture_backend("screen")
                return screen_image

            self._record_capture_backend("window")
            return image

    def _record_capture_backend(self, backend: str) -> None:
        """Throttle capture backend switch logs to avoid log flood under fallback."""
        now = time.time()
        if backend == self._last_capture_backend:
            return
        if (now - self._last_capture_backend_log_ts) < self.capture_backend_log_interval:
            self._last_capture_backend = backend
            return

        self._last_capture_backend = backend
        self._last_capture_backend_log_ts = now
        if backend == "window":
            self.logger.info("当前捕捉通道: 窗口DC")
        elif backend == "print_window":
            self.logger.info("当前捕捉通道: PrintWindow")
        elif backend == "screen":
            self.logger.info("当前捕捉通道: 屏幕区域抓取")

    def window_to_screen(self, window_x: int, window_y: int) -> Tuple[int, int]:
        """Convert a window-local point to absolute screen coords."""
        if self.capture_coordinate_space == "client":
            try:
                self._ensure_windows_api()
                if not self.hwnd:
                    raise RuntimeError("窗口未初始化")
                client_left, client_top = win32gui.ClientToScreen(self.hwnd, (0, 0))
                return int(client_left) + int(window_x), int(client_top) + int(window_y)
            except Exception:
                pass
        left, top, _, _ = self.get_window_rect()
        return left + int(window_x), top + int(window_y)

    def get_window_scale(self) -> float:
        """Get horizontal scaling ratio vs base width."""
        if not self.is_window_ready():
            return 1.0

        with self._window_lock:
            if self.strict_aspect_ratio:
                self.enforce_aspect_ratio()

            if self.aspect_ratio_measure_space == "client":
                left, _, right, _ = self.get_client_rect()
            else:
                left, _, right, _ = self.get_window_rect()
            current_width = max(right - left, 1)
            self.current_scale = current_width / max(self.base_width, 1)
            return self.current_scale

    def _compute_corrected_size(self, width: int, height: int) -> Tuple[int, int]:
        """Compute aspect-ratio-corrected size according to configured basis."""
        width = max(int(width), 1)
        height = max(int(height), 1)

        current_ratio = width / max(height, 1)
        if abs(current_ratio - self.target_ratio) <= self.aspect_tolerance:
            return width, height

        basis = self.aspect_resize_basis
        if basis == "auto" and self._last_window_size:
            last_w, last_h = self._last_window_size
            delta_w = abs(width - last_w) / max(last_w, 1)
            delta_h = abs(height - last_h) / max(last_h, 1)
            if abs(delta_h - delta_w) > 0.02:
                basis = "height" if delta_h > delta_w else "width"

        if basis == "auto":
            by_width_h = max(int(round(width / self.target_ratio)), 1)
            by_height_w = max(int(round(height * self.target_ratio)), 1)
            diff_by_width = abs(by_width_h - height) / max(height, 1)
            diff_by_height = abs(by_height_w - width) / max(width, 1)
            basis = "width" if diff_by_width <= diff_by_height else "height"

        if basis == "height":
            corrected_width = max(int(round(height * self.target_ratio)), 1)
            return corrected_width, height

        corrected_height = max(int(round(width / self.target_ratio)), 1)
        return width, corrected_height

    def enforce_aspect_ratio(self) -> None:
        """Adjust current window to keep the target aspect ratio."""
        if not self.strict_aspect_ratio:
            return

        if not self.is_window_ready():
            return

        with self._window_lock:
            if not self.allow_minimized_capture and win32gui.IsIconic(self.hwnd):
                return

            left, top, right, bottom = self.get_window_rect()
            window_width = max(right - left, 1)
            window_height = max(bottom - top, 1)
            if self.aspect_ratio_measure_space == "client":
                c_left, c_top, c_right, c_bottom = self.get_client_rect()
                width = max(c_right - c_left, 1)
                height = max(c_bottom - c_top, 1)
            else:
                width = window_width
                height = window_height

            corrected_width, corrected_height = self._compute_corrected_size(width, height)
            if corrected_width == width and corrected_height == height:
                self._last_window_size = (width, height)
                return

            if self.aspect_ratio_measure_space == "client":
                corrected_window_width = max(1, window_width + (corrected_width - width))
                corrected_window_height = max(1, window_height + (corrected_height - height))
            else:
                corrected_window_width = corrected_width
                corrected_window_height = corrected_height

            win32gui.SetWindowPos(
                self.hwnd,
                None,
                left,
                top,
                corrected_window_width,
                corrected_window_height,
                win32con.SWP_NOZORDER | win32con.SWP_SHOWWINDOW,
            )
            self._last_window_size = (corrected_width, corrected_height)
            self.logger.info(
                "窗口比例已纠正(%s): %sx%s -> %sx%s",
                self.aspect_ratio_measure_space,
                width,
                height,
                corrected_width,
                corrected_height,
            )

    def _monitor_loop(self) -> None:
        while self.monitoring:
            try:
                if self.strict_aspect_ratio:
                    self.enforce_aspect_ratio()
            except Exception as exc:  # pragma: no cover - runtime side effect
                self.logger.error("窗口监控错误: %s", exc)
            time.sleep(self.monitor_interval)

    def start_monitoring(self) -> None:
        """Start background monitor thread."""
        if self.monitoring:
            return

        self.monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        self.logger.info("窗口监控已启动")

    def stop_monitoring(self) -> None:
        """Stop background monitor thread."""
        self.monitoring = False
        thread = self._monitor_thread
        self._monitor_thread = None
        if thread and thread.is_alive():
            thread.join(timeout=1.0)
        self.logger.info("窗口监控已停止")
