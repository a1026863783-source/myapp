"""Unit tests for window manager baseline behaviors."""

import unittest
from PIL import Image

import core.window_manager as window_manager
from core.window_manager import WindowManager


class WindowManagerTests(unittest.TestCase):
    def _config(self):
        return {
            "window": {
                "game_window_name": "斗地主",
                "target_aspect_ratio": 16 / 9,
                "base_width": 1280,
                "base_height": 720,
                "monitor_interval": 0.01,
                "aspect_tolerance": 0.05,
                "allow_partial_title_match": True,
                "strict_aspect_ratio": True,
                "enforce_before_capture": True,
                "aspect_resize_basis": "auto",
            }
        }

    def test_get_window_scale_without_hwnd(self) -> None:
        wm = WindowManager(self._config())
        self.assertEqual(wm.get_window_scale(), 1.0)

    def test_monitor_start_stop_without_hwnd(self) -> None:
        wm = WindowManager(self._config())
        wm.start_monitoring()
        self.assertTrue(wm.monitoring)
        wm.stop_monitoring()
        self.assertFalse(wm.monitoring)

    def test_windows_api_guard_when_unavailable(self) -> None:
        wm = WindowManager(self._config())
        if window_manager.win32gui is None:
            with self.assertRaises(RuntimeError):
                wm.list_visible_windows()
        else:
            # On Windows CI this path stays valid and should not raise.
            wm.list_visible_windows()

    def test_compute_corrected_size_by_width(self) -> None:
        cfg = self._config()
        cfg["window"]["aspect_resize_basis"] = "width"
        wm = WindowManager(cfg)
        width, height = wm._compute_corrected_size(1000, 700)
        self.assertEqual(width, 1000)
        self.assertEqual(height, 562)

    def test_compute_corrected_size_auto_prefers_changed_dimension(self) -> None:
        cfg = self._config()
        cfg["window"]["aspect_resize_basis"] = "auto"
        wm = WindowManager(cfg)
        wm._last_window_size = (1280, 720)

        # Height changed more than width -> correct by height and update width.
        corrected_width, corrected_height = wm._compute_corrected_size(1284, 800)
        self.assertEqual(corrected_height, 800)
        self.assertEqual(corrected_width, 1422)

    def test_resolve_capture_rect_client_mode(self) -> None:
        cfg = self._config()
        cfg["window"]["capture_coordinate_space"] = "client"
        wm = WindowManager(cfg)
        wm._get_client_rect_screen = lambda: (130, 170, 1130, 770)
        self.assertEqual(wm._resolve_capture_rect((100, 120, 1140, 790)), (130, 170, 1130, 770))

    def test_resolve_capture_rect_window_fallback_when_client_missing(self) -> None:
        cfg = self._config()
        cfg["window"]["capture_coordinate_space"] = "client"
        wm = WindowManager(cfg)
        wm._get_client_rect_screen = lambda: None
        self.assertEqual(wm._resolve_capture_rect((100, 120, 1140, 790)), (100, 120, 1140, 790))

    def test_crop_to_rect_returns_expected_size(self) -> None:
        src = Image.new("RGB", (100, 80), color=(0, 0, 0))
        cropped = WindowManager._crop_to_rect(
            image=src,
            source_rect=(10, 20, 110, 100),
            target_rect=(30, 35, 90, 75),
        )
        self.assertEqual(cropped.size, (60, 40))


if __name__ == "__main__":
    unittest.main()
