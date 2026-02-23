"""
Background worker thread for running the automation loop without freezing the UI.
"""
from __future__ import annotations

from collections import Counter
import logging
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from core.action_controller import ActionController
from core.ai_interface import AIInterface
from core.recognizer import Recognizer
from core.state_machine import GamePhase, StateMachine
from core.window_manager import WindowManager
from utils.logger import save_debug_screenshot

RANK_TO_ENV: Dict[str, int] = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 17,
    "X": 20,
    "B": 20,
    "SMALL_JOKER": 20,
    "小王": 20,
    "D": 30,
    "R": 30,
    "BIG_JOKER": 30,
    "大王": 30,
}


class AutomationWorker(QObject):
    """
    Worker object that runs the main game loop.
    Designed to be moved to a QThread.
    """

    # Signals for UI updates
    log_signal = pyqtSignal(str, str)  # level, message
    state_update_signal = pyqtSignal(dict)  # phase, hand, etc.
    preview_update_signal = pyqtSignal(object, dict)  # PIL Image, recognition data
    backend_trace_signal = pyqtSignal(dict)  # backend payload/response diagnostics
    stopped_signal = pyqtSignal()

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.initialized = False
        self.running = False
        self._stop_requested = threading.Event()
        self.paused = False
        self.safe_mode = False  # Dry-run
        self.request_step = False  # Signal to take one step
        self._last_action_preview_ts = 0.0
        self._last_main_preview_ts = 0.0
        self._last_debug_screenshot_ts = 0.0
        self._debug_screenshot_min_interval = max(
            0.0,
            float(self.config.get("logging", {}).get("screenshot_min_interval", 1.0)),
        )
        ui_cfg = self.config.get("ui", {})
        self._live_preview_enabled = bool(ui_cfg.get("live_preview_enabled", True))
        self._live_preview_interval = max(
            0.01,
            float(ui_cfg.get("live_preview_interval", 0.03)),
        )
        self._main_preview_interval = max(
            0.02,
            float(ui_cfg.get("main_preview_interval", 0.06)),
        )
        window_cfg = self.config.get("window", {})
        self._loop_interval_idle = max(0.01, float(window_cfg.get("monitor_interval", 0.05)))
        self._loop_interval_active = max(
            0.01,
            float(window_cfg.get("active_monitor_interval", min(self._loop_interval_idle, 0.02))),
        )
        self._preview_thread: Optional[threading.Thread] = None
        self._preview_running = False
        self._latest_preview_state: Dict[str, Any] = {}
        self._latest_preview_image = None
        self._latest_preview_ts = 0.0
        self._live_preview_stale_timeout = max(
            0.06,
            float(ui_cfg.get("live_preview_stale_timeout", 0.12)),
        )
        self.single_game = bool(ui_cfg.get("single_game_default", False))
        self._single_game_end_handled = False
        self._last_post_game_click_ts = 0.0
        self._post_game_click_interval = max(
            0.2,
            float(self.config.get("operation", {}).get("post_game_click_interval", 0.6)),
        )
        self._post_game_safe_mode_warned = False
        self._last_post_game_missing_log_ts = 0.0
        self._last_played_event_sig: Tuple[str, Tuple[str, ...]] = ("", tuple())
        self._last_pass_banner_sig: Tuple[str, ...] = tuple()
        self._last_region_cards_sig: Tuple[Tuple[str, ...], Tuple[str, ...]] = (tuple(), tuple())
        self._last_bottom_cards_sig: Tuple[str, ...] = tuple()
        self._last_history_logged_len = 0
        self._analysis_round_active = False
        self._analysis_bid_score: Optional[float] = None
        self._analysis_bid_source: str = "-"
        self._analysis_bid_suggestion: str = "-"
        self._analysis_score_hand_count: int = 0
        self._analysis_landlord_rescored = False
        self._analysis_bid_adapter = None
        self._analysis_bid_adapter_init_attempted = False
        self._analysis_bid_adapter_error_logged = False
        self._sticky_decision_key: Optional[Tuple[Any, ...]] = None
        self._sticky_decision_payload: Optional[Dict[str, Any]] = None

        # Core components
        self.window_mgr: Optional[WindowManager] = None
        self.recognizer: Optional[Recognizer] = None
        self.state_machine: Optional[StateMachine] = None
        self.ai_interface: Optional[AIInterface] = None
        self.action_controller: Optional[ActionController] = None

    def initialize(self) -> bool:
        """Initialize all core components."""
        if self.initialized:
            return True
        try:
            self.log_signal.emit("INFO", "=== 初始化核心组件 ===")
            
            self.window_mgr = WindowManager(self.config)
            self.recognizer = Recognizer(self.window_mgr, self.config)
            self.state_machine = StateMachine()
            
            ai_cfg = self.config["ai_backend"]
            self.ai_interface = AIInterface(
                ai_cfg["endpoint"],
                ai_cfg["timeout"],
                max_retries=ai_cfg.get("max_retries", 2),
                backoff_initial=ai_cfg.get("retry_backoff_initial", 0.3),
            )
            
            self.action_controller = ActionController(
                self.window_mgr,
                self.recognizer,
                self.config,
                on_state_observed=self._on_action_state_observed,
            )
            
            # Initial window check
            if not self.window_mgr.find_window():
                self.log_signal.emit("ERROR", "未找到游戏窗口！请确保游戏已启动。")
                return False

            # Capture once to ensure target window is actually capturable.
            try:
                screenshot = self.window_mgr.capture_window()
                if screenshot.getbbox() is None:
                    self.log_signal.emit("ERROR", "窗口截图为空黑屏，请确认游戏窗口未最小化且在前台。")
                    return False
            except Exception as exc:
                self.log_signal.emit("ERROR", f"窗口捕捉失败: {exc}")
                return False

            self.initialized = True
            self.log_signal.emit("INFO", "核心组件初始化完成")
            return True
        except Exception as e:
            self.log_signal.emit("ERROR", f"初始化异常: {str(e)}")
            self.log_signal.emit("ERROR", traceback.format_exc())
            return False

    @pyqtSlot()
    def start(self):
        """Initialize then run main loop in worker thread."""
        if self.running:
            self.log_signal.emit("WARN", "自动化已在运行中")
            return
        if not self.initialize():
            self.stopped_signal.emit()
            return
        self.process_loop()

    def process_loop(self):
        """Main execution loop."""
        self._stop_requested.clear()
        self.running = True
        self._single_game_end_handled = False
        self._analysis_round_active = False
        self._reset_analysis_cache()
        self._last_played_event_sig = ("", tuple())
        self._last_pass_banner_sig = tuple()
        self._last_region_cards_sig = (tuple(), tuple())
        self._last_bottom_cards_sig = tuple()
        self._last_history_logged_len = 0
        self._sticky_decision_key = None
        self._sticky_decision_payload = None

        if self.recognizer:
            try:
                self.recognizer.reset_runtime_cache()
            except Exception:
                pass
        if self.state_machine:
            self.state_machine.reset_for_new_game()
        self.log_signal.emit("INFO", "自动化流程已启动")

        # Start window monitoring
        if self.window_mgr:
            self.window_mgr.start_monitoring()
        self._start_live_preview()

        while self.running and (not self._stop_requested.is_set()):
            try:
                if self._stop_requested.is_set():
                    break
                # Handle pause
                if self.paused and not self.request_step:
                    time.sleep(0.1)
                    continue

                # Consumed the step request
                if self.request_step:
                    self.request_step = False

                if not self.window_mgr or not self.recognizer or not self.state_machine or not self.ai_interface or not self.action_controller:
                     self.log_signal.emit("ERROR", "组件未初始化")
                     break

                # 1. Perception
                recognized_data = self.recognizer.get_current_state()
                self._log_recognition_state(recognized_data)

                # Keep latest state for live preview overlays.
                if "screenshot" in recognized_data:
                    self._latest_preview_state = recognized_data
                    self._latest_preview_image = recognized_data.get("screenshot")
                    self._latest_preview_ts = time.time()

                # If dedicated live preview is disabled, emit from main loop with throttle.
                if not self._live_preview_enabled and "screenshot" in recognized_data:
                    now = time.time()
                    if (now - self._last_main_preview_ts) >= self._main_preview_interval:
                        self._last_main_preview_ts = now
                # 2. Update State
                self.state_machine.update_state(recognized_data)
                
                # 3. Emit Update
                # Inject raw recognition signals for instant UI feedback, overriding history latency.
                # Map keys to what InfoPanel expects.
                context = self.state_machine.get_game_context()
                context["recognized_played_regions"] = recognized_data.get("played_cards_regions", {})
                context["recognized_played_event"] = recognized_data.get("played_cards", {})
                context["recognized_pass_banner_players"] = recognized_data.get("system_pass_banner_players", [])
                raw_mode = bool(recognized_data.get("raw_recognition_no_validation", False))
                context["recognized_raw_no_validation"] = raw_mode
                if raw_mode:
                    if isinstance(recognized_data.get("hand_cards"), list):
                        context["my_hand"] = list(recognized_data.get("hand_cards", []))
                    if isinstance(recognized_data.get("landlord_bottom_cards"), list):
                        context["landlord_bottom_cards"] = list(
                            recognized_data.get("landlord_bottom_cards", [])
                        )
                    if isinstance(recognized_data.get("buttons"), list):
                        context["buttons"] = list(recognized_data.get("buttons", []))
                    if isinstance(recognized_data.get("turn_indicator"), str):
                        context["turn_indicator"] = str(recognized_data.get("turn_indicator"))
                
                self.state_update_signal.emit(context)

                # If dedicated live preview is disabled, emit from main loop with throttle.
                if not self._live_preview_enabled and "screenshot" in recognized_data:
                    now = time.time()
                    if (now - self._last_main_preview_ts) >= self._main_preview_interval:
                        self._last_main_preview_ts = now
                        self.preview_update_signal.emit(recognized_data["screenshot"], recognized_data)

                # Save debug screenshot if enabled
                if self.config["logging"].get("save_screenshots", False):
                    now = time.time()
                    if (now - self._last_debug_screenshot_ts) >= self._debug_screenshot_min_interval:
                        save_debug_screenshot(
                            recognized_data["screenshot"],
                            "ui_loop",
                            self.config["logging"].get("screenshot_dir", "logs/debug_screenshots"),
                        )
                        self._last_debug_screenshot_ts = now

                # 2. State Update
                game_context = self._update_state_from_recognition(
                    recognized_data,
                    emit_ui=True,
                    log_history_updates=True,
                    include_analysis=True,
                )

                if game_context.get("phase") == "game_over":
                    if self.single_game and not self._single_game_end_handled:
                        self._single_game_end_handled = True
                        self.log_signal.emit("INFO", "单局模式：检测到本局结束，自动停止。")
                        self.running = False
                        continue
                    if not self.single_game:
                        self._single_game_end_handled = True
                        if self.safe_mode:
                            if not self._post_game_safe_mode_warned:
                                self.log_signal.emit("WARN", "[安全模式] 检测到结算界面，跳过自动开新局点击")
                                self._post_game_safe_mode_warned = True
                        else:
                            self._post_game_safe_mode_warned = False
                            self._try_advance_to_next_game(recognized_data)
                        self._loop_sleep(game_context)
                        continue
                else:
                    self._single_game_end_handled = False
                    self._post_game_safe_mode_warned = False
                    self._last_post_game_missing_log_ts = 0.0

                # 3. Decision & Action
                if self.state_machine.should_take_action():
                    if self._stop_requested.is_set():
                        break
                    self.log_signal.emit("INFO", f"需要决策 - 阶段: {game_context['phase']}")

                    backend_payload = self._build_backend_payload(game_context, recognized_data)
                    self._log_backend_input(backend_payload)
                    request_summary = self._build_request_summary(backend_payload)
                    decision_key = self._build_decision_sticky_key(game_context)
                    if self._sticky_decision_key != decision_key:
                        self._sticky_decision_key = None
                        self._sticky_decision_payload = None
                    trace_base = {
                        "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                        "request_summary": request_summary,
                        "request_payload": backend_payload,
                    }
                    try:
                        decision: Optional[Dict[str, Any]] = None
                        if (
                            self._sticky_decision_key == decision_key
                            and isinstance(self._sticky_decision_payload, dict)
                        ):
                            decision = dict(self._sticky_decision_payload)
                            elapsed_ms = 0
                            self.backend_trace_signal.emit(
                                {
                                    **trace_base,
                                    "status": "sticky",
                                    "elapsed_ms": elapsed_ms,
                                    "response": decision,
                                }
                            )
                        else:
                            decision = self._try_fast_local_decision(game_context)
                        if decision is not None and self._sticky_decision_payload is None:
                            elapsed_ms = 0
                            self.backend_trace_signal.emit(
                                {
                                    **trace_base,
                                    "status": "local",
                                    "elapsed_ms": elapsed_ms,
                                    "response": decision,
                                }
                            )
                        elif decision is None:
                            self.logger.info("决策请求摘要: %s", request_summary)
                            decide_started = time.time()
                            decision = self.ai_interface.decide(backend_payload)
                            elapsed_ms = int((time.time() - decide_started) * 1000)
                            self.backend_trace_signal.emit(
                                {
                                    **trace_base,
                                    "status": "ok",
                                    "elapsed_ms": elapsed_ms,
                                    "response": decision,
                                }
                            )
                        if decision is None:
                            raise RuntimeError("决策结果为空")
                        decision = self._normalize_decision_for_buttons(decision, game_context)
                        self._sticky_decision_key = decision_key
                        self._sticky_decision_payload = dict(decision)
                        self._update_analysis_from_decision(decision, game_context)
                        self._attach_analysis_context(game_context)
                        self.logger.info("决策响应: %s", decision)
                        self._log_backend_output(decision)
                        self.log_signal.emit("INFO", f"AI建议: {decision}")
                        self.state_update_signal.emit(
                            {
                                **game_context,
                                "last_decision": decision,
                            }
                        )
                        
                        if self._stop_requested.is_set():
                            break
                        if not self.safe_mode:
                            success = self._execute_decision(decision, observed_state=recognized_data)
                            if success:
                                self._sticky_decision_key = None
                                self._sticky_decision_payload = None
                                self.log_signal.emit("INFO", "操作执行成功")
                            else:
                                self.log_signal.emit("WARN", "操作执行失败")
                                self._log_action_failure_snapshot(
                                    action=decision.get("action"),
                                    decision=decision,
                                )
                        else:
                            self.log_signal.emit("WARN", "[安全模式] 跳过实际点击")

                    except Exception as e:
                        self.backend_trace_signal.emit(
                            {
                                **trace_base,
                                "status": "error",
                                "error": str(e),
                            }
                        )
                        self.log_signal.emit("ERROR", f"AI决策或执行失败: {e}")
                
                self._loop_sleep(game_context)

            except Exception as e:
                self._sticky_decision_key = None
                self._sticky_decision_payload = None
                self.log_signal.emit("ERROR", f"循环异常: {e}")
                self.log_signal.emit("ERROR", traceback.format_exc())
                time.sleep(1)

        # Cleanup
        self._stop_live_preview()
        if self.window_mgr:
            self.window_mgr.stop_monitoring()
        self.stopped_signal.emit()
        self.log_signal.emit("INFO", "自动化流程已停止")

    def _start_live_preview(self) -> None:
        if not self._live_preview_enabled or not self.window_mgr or self._preview_running:
            return
        self._preview_running = True
        self._preview_thread = threading.Thread(
            target=self._live_preview_loop,
            name="live_preview_loop",
            daemon=True,
        )
        self._preview_thread.start()
        self.log_signal.emit("INFO", f"实时预览已开启 ({self._live_preview_interval:.2f}s/帧)")

    def _stop_live_preview(self) -> None:
        self._preview_running = False
        if self._preview_thread and self._preview_thread.is_alive():
            self._preview_thread.join(timeout=1.0)
        self._preview_thread = None

    def _live_preview_loop(self) -> None:
        while self._preview_running:
            try:
                if not self.window_mgr:
                    time.sleep(self._live_preview_interval)
                    continue
                now = time.time()
                state = dict(self._latest_preview_state) if isinstance(self._latest_preview_state, dict) else {}
                screenshot = None
                if self._latest_preview_image is not None and (now - self._latest_preview_ts) <= self._live_preview_stale_timeout:
                    screenshot = self._latest_preview_image
                    state["preview_source"] = "cached"
                else:
                    screenshot = self.window_mgr.capture_window()
                    self._latest_preview_image = screenshot
                    self._latest_preview_ts = now
                    state["preview_source"] = "live_capture"
                state["preview_mode"] = "live"
                self.preview_update_signal.emit(screenshot, state)
            except Exception:
                # Keep loop alive; main loop handles critical failures.
                pass
            time.sleep(self._live_preview_interval)

    def _normalize_decision_for_buttons(
        self,
        decision: Dict[str, Any],
        game_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Coerce impossible actions under current visible controls."""
        if not isinstance(decision, dict):
            return decision

        buttons = game_context.get("buttons", [])
        if not isinstance(buttons, list):
            return decision

        phase = str(game_context.get("phase", "")).strip().lower()
        if phase != "playing" or not bool(game_context.get("is_my_turn")):
            return decision

        only_play_button = "play" in buttons and "pass" not in buttons and "yaobuqi" not in buttons
        if only_play_button and decision.get("action") == "pass":
            self.logger.warning(
                "检测到仅可先手出牌(only-play)但后端返回pass，已改写为play(空cards触发客户端默认出牌)"
            )
            return {
                **decision,
                "action": "play",
                "cards": [],
                "_coerced_by_ui": "only_play_button",
            }

        return decision

    def _try_fast_local_decision(self, game_context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Bypass backend for deterministic pass-only states."""
        if str(game_context.get("phase", "")).strip().lower() != "playing":
            return None
        if not bool(game_context.get("is_my_turn")):
            return None
        buttons = game_context.get("buttons", [])
        if not isinstance(buttons, list):
            return None
        action_buttons = {b for b in buttons if b in {"play", "pass", "yaobuqi"}}
        if action_buttons in ({"pass"}, {"yaobuqi"}, {"pass", "yaobuqi"}):
            return {
                "action": "pass",
                "_local_fast_path": "pass_only_buttons",
            }
        return None

    def _try_advance_to_next_game(self, recognized_data: Dict[str, Any]) -> None:
        """Auto-click continue/start buttons when single-game mode is disabled."""
        if not self.action_controller:
            return

        now = time.time()
        if (now - self._last_post_game_click_ts) < self._post_game_click_interval:
            return

        buttons = recognized_data.get("buttons", [])
        button_positions = recognized_data.get("button_positions", {})
        if not isinstance(buttons, list):
            buttons = []

        candidates = [name for name in ("continue_game", "start_game") if name in buttons]
        if not candidates:
            if (now - self._last_post_game_missing_log_ts) >= 2.0:
                self._last_post_game_missing_log_ts = now
                self.log_signal.emit("WARN", "结算后未识别到继续游戏/开始游戏按钮，等待下一帧")
            return

        state = {
            "buttons": buttons,
            "button_positions": button_positions if isinstance(button_positions, dict) else {},
        }
        clicked_name = self.action_controller.advance_to_next_game(state=state)
        self._last_post_game_click_ts = now
        if clicked_name:
            action_text = "继续游戏" if clicked_name == "continue_game" else "开始游戏"
            self.log_signal.emit("INFO", f"自动新开局：已点击{action_text}")
            self._last_post_game_missing_log_ts = 0.0
            if self.state_machine:
                self.state_machine.reset_for_new_game()

    @staticmethod
    def _normalize_rank_token(token: object) -> str:
        text = str(token).strip()
        if not text:
            return ""
        text = (
            text.replace("♠", "")
            .replace("♥", "")
            .replace("♦", "")
            .replace("♣", "")
            .replace("黑桃", "")
            .replace("红桃", "")
            .replace("方块", "")
            .replace("梅花", "")
            .upper()
        )
        if text in {"10", "T"}:
            return "10"
        if text in {"J", "Q", "K", "A", "2", "3", "4", "5", "6", "7", "8", "9"}:
            return text
        if text in {"X", "B", "SMALL_JOKER", "SMALLJOKER", "小王"}:
            return "小王"
        if text in {"D", "R", "BIG_JOKER", "BIGJOKER", "大王"}:
            return "大王"
        return ""

    def _to_env_cards(self, cards: Any) -> List[int]:
        out: List[int] = []
        if not isinstance(cards, list):
            return out
        for token in cards:
            rank = self._normalize_rank_token(token)
            if not rank:
                continue
            env = RANK_TO_ENV.get(rank)
            if env is not None:
                out.append(int(env))
        return out

    @staticmethod
    def _format_call_suggestion(decision: Dict[str, Any]) -> str:
        action = str(decision.get("action", "")).strip().lower()
        if action != "call":
            return "-"
        call_value = bool(decision.get("value", False))
        level = int(decision.get("bid_level", 0) or 0)
        if (not call_value) or level <= 0:
            return "不叫/不抢"
        if level == 1:
            return "叫/抢地主"
        if level == 2:
            return "叫/抢 + 加倍"
        return "叫/抢 + 超级加倍"

    def _reset_analysis_cache(self) -> None:
        self._analysis_bid_score = None
        self._analysis_bid_source = "-"
        self._analysis_bid_suggestion = "-"
        self._analysis_score_hand_count = 0
        self._analysis_landlord_rescored = False

    def _maybe_start_new_round_analysis(self, game_context: Dict[str, Any]) -> None:
        phase = str(game_context.get("phase", "")).strip().lower()
        history = game_context.get("played_history", [])
        history_len = len(history) if isinstance(history, list) else 0

        if phase == "calling" and history_len == 0:
            if not self._analysis_round_active:
                self._reset_analysis_cache()
                self._analysis_round_active = True
            return

        if phase == "game_over":
            self._analysis_round_active = False

    def _get_local_bid_adapter(self):
        if self._analysis_bid_adapter_init_attempted:
            return self._analysis_bid_adapter
        self._analysis_bid_adapter_init_attempted = True

        try:
            from backend.alphadou_bidding import AlphaDouBidAdapter
        except Exception as exc:
            self.log_signal.emit("WARN", f"手牌分析模型导入失败: {exc}")
            self._analysis_bid_adapter = None
            return None

        project_root = Path(__file__).resolve().parents[1]
        weights = project_root / "AlphaDou-main" / "baseline" / "SLModel" / "bid_weights_new.pkl"
        self._analysis_bid_adapter = AlphaDouBidAdapter(weights)
        return self._analysis_bid_adapter

    def _predict_local_bid_score(self, my_hand_env: List[int]) -> Optional[float]:
        adapter = self._get_local_bid_adapter()
        if adapter is None:
            return None
        try:
            score = adapter.predict_score(my_hand_env)
        except Exception as exc:
            self.log_signal.emit("WARN", f"手牌分析评分失败: {exc}")
            return None

        if score is None and getattr(adapter, "load_error", "") and (not self._analysis_bid_adapter_error_logged):
            self.log_signal.emit("WARN", f"手牌分析模型不可用: {adapter.load_error}")
            self._analysis_bid_adapter_error_logged = True
        return float(score) if isinstance(score, (int, float)) else None

    def _update_analysis_from_decision(
        self,
        decision: Dict[str, Any],
        game_context: Dict[str, Any],
    ) -> None:
        if not isinstance(decision, dict):
            return
        if str(decision.get("action", "")).strip().lower() != "call":
            return

        self._analysis_bid_suggestion = self._format_call_suggestion(decision)
        debug = decision.get("debug", {})
        if not isinstance(debug, dict):
            debug = {}

        bid_score = debug.get("bid_score")
        if isinstance(bid_score, (int, float)):
            self._analysis_bid_score = float(bid_score)
            self._analysis_bid_source = str(debug.get("bid_source", "-"))
            self._analysis_score_hand_count = int(debug.get("hand_count", 0) or 0)
            return

        if self._analysis_bid_score is None:
            env_hand = self._to_env_cards(game_context.get("my_hand", []))
            if len(env_hand) >= 17:
                fallback_score = self._predict_local_bid_score(env_hand)
                if fallback_score is not None:
                    self._analysis_bid_score = fallback_score
                    self._analysis_bid_source = "local_alphadou"
                    self._analysis_score_hand_count = len(env_hand)

    def _try_refresh_landlord_analysis_score(self, game_context: Dict[str, Any]) -> None:
        if self._analysis_landlord_rescored:
            return

        phase = str(game_context.get("phase", "")).strip().lower()
        if phase != "playing":
            return
        if str(game_context.get("my_position", "")).strip().lower() != "landlord":
            return

        bottom_cards = game_context.get("landlord_bottom_cards", [])
        if not (isinstance(bottom_cards, list) and len(bottom_cards) == 3):
            return

        env_hand = self._to_env_cards(game_context.get("my_hand", []))
        if len(env_hand) < 20:
            env_bottom = self._to_env_cards(bottom_cards)
            if len(env_bottom) == 3:
                hand_counter = Counter(env_hand)
                bottom_counter = Counter(env_bottom)
                for rank, cnt in bottom_counter.items():
                    miss = max(0, int(cnt) - int(hand_counter.get(rank, 0)))
                    if miss > 0:
                        env_hand.extend([int(rank)] * miss)
                        hand_counter[rank] += miss

        if len(env_hand) != 20:
            return

        rescored = self._predict_local_bid_score(env_hand)
        if rescored is None:
            return

        self._analysis_bid_score = float(rescored)
        self._analysis_bid_source = "local_alphadou(20)"
        self._analysis_score_hand_count = 20
        self._analysis_landlord_rescored = True
        self.log_signal.emit("INFO", f"[手牌分析] 地主20张重评分: {self._analysis_bid_score:.3f}")

    def _attach_analysis_context(self, game_context: Dict[str, Any]) -> None:
        if not isinstance(game_context, dict):
            return
        phase = str(game_context.get("phase", "")).strip().lower()
        role = str(game_context.get("my_position", "")).strip().lower()
        display_hand_count = int(self._analysis_score_hand_count or 0)
        if role == "landlord":
            display_hand_count = 20
        elif role in {"landlord_up", "landlord_down"}:
            display_hand_count = 17

        game_context["analysis_bid_score"] = self._analysis_bid_score
        game_context["analysis_bid_source"] = self._analysis_bid_source
        game_context["analysis_score_hand_count"] = display_hand_count
        game_context["analysis_manual_mode"] = bool(self.safe_mode)
        game_context["analysis_bid_suggestion"] = (
            self._analysis_bid_suggestion if phase == "calling" else "-"
        )

    def _build_backend_payload(
        self,
        game_context: Dict[str, Any],
        recognized_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build backend payload with full decision-critical context."""
        landlord_bottom_cards = game_context.get("landlord_bottom_cards", [])
        if not (isinstance(landlord_bottom_cards, list) and len(landlord_bottom_cards) == 3):
            landlord_bottom_cards = []

        payload: Dict[str, Any] = {
            "phase": game_context.get("phase"),
            "my_position": game_context.get("my_position"),
            "my_position_id": game_context.get("my_position_id"),
            "my_hand": game_context.get("my_hand", []),
            "landlord_bottom_cards": landlord_bottom_cards,
            "played_history": game_context.get("played_history", []),
            "last_played": game_context.get("last_played", []),
            "last_played_by": game_context.get("last_played_by"),
            "is_my_turn": bool(game_context.get("is_my_turn")),
            "buttons": recognized_data.get("buttons", game_context.get("buttons", [])),
            "turn_indicator": recognized_data.get("turn_indicator", game_context.get("turn_indicator")),
            # Extra diagnostics for backend trace / future strategy improvements.
            "landlord_badges": recognized_data.get("landlord_badges", []),
            "system_pass_banner_players": recognized_data.get("system_pass_banner_players", []),
            "played_cards_regions": recognized_data.get("played_cards_regions", {}),
        }
        return payload

    def _update_state_from_recognition(
        self,
        recognized_data: Dict[str, Any],
        *,
        emit_ui: bool,
        log_history_updates: bool,
        include_analysis: bool = True,
    ) -> Dict[str, Any]:
        """
        Apply one recognition frame to state machine and optionally emit UI context.

        This helper is shared by both the main loop and action-time verification
        callbacks so InfoPanel can stay in sync even while action execution blocks.
        """
        if not self.state_machine:
            return {}

        self.state_machine.update_state(recognized_data)
        game_context = self.state_machine.get_game_context()
        game_context["buttons"] = recognized_data.get("buttons", [])
        game_context["turn_indicator"] = recognized_data.get("turn_indicator")
        game_context["recognized_played_regions"] = recognized_data.get("played_cards_regions", {})
        game_context["recognized_played_event"] = recognized_data.get("played_cards", {})
        game_context["recognized_pass_banner_players"] = recognized_data.get("system_pass_banner_players", [])
        game_context["recognized_landlord_badges"] = recognized_data.get("landlord_badges", [])
        if include_analysis:
            self._maybe_start_new_round_analysis(game_context)
            self._try_refresh_landlord_analysis_score(game_context)
            self._attach_analysis_context(game_context)

        if isinstance(self._sticky_decision_payload, dict):
            game_context["last_decision"] = dict(self._sticky_decision_payload)

        if log_history_updates:
            self._log_state_history_updates(game_context)
        if emit_ui:
            self.state_update_signal.emit(game_context)
        return game_context

    @staticmethod
    def _build_request_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Compact summary shown in logs/UI backend panel."""
        hand = payload.get("my_hand", [])
        history = payload.get("played_history", [])
        history_tail = []
        if isinstance(history, list):
            for item in history[-4:]:
                if not isinstance(item, dict):
                    continue
                player = str(item.get("player", "")).strip().lower()
                cards = item.get("cards", [])
                if isinstance(cards, list) and cards:
                    action_text = " ".join(str(c) for c in cards)
                else:
                    action_text = "系统公示不出"
                history_tail.append(f"{player}:{action_text}")
        return {
            "phase": payload.get("phase"),
            "my_position": payload.get("my_position"),
            "my_position_id": payload.get("my_position_id"),
            "is_my_turn": payload.get("is_my_turn"),
            "hand_count": len(hand) if isinstance(hand, list) else 0,
            "last_played": payload.get("last_played", []),
            "last_played_by": payload.get("last_played_by"),
            "buttons": payload.get("buttons", []),
            "turn_indicator": payload.get("turn_indicator"),
            "landlord_bottom_cards": payload.get("landlord_bottom_cards", []),
            "played_history_len": len(history) if isinstance(history, list) else 0,
            "played_history_tail": history_tail,
            "system_pass_banner_players": payload.get("system_pass_banner_players", []),
        }

    @staticmethod
    def _build_decision_sticky_key(game_context: Dict[str, Any]) -> Tuple[Any, ...]:
        """Build a stable key for reusing the same decision within one unchanged turn context."""
        history = game_context.get("played_history", [])
        history_len = len(history) if isinstance(history, list) else 0
        buttons = game_context.get("buttons", [])
        buttons_sig: Tuple[str, ...] = tuple(sorted(str(b) for b in buttons)) if isinstance(buttons, list) else tuple()
        last_played = game_context.get("last_played", [])
        last_played_sig: Tuple[str, ...] = tuple(str(c) for c in last_played) if isinstance(last_played, list) else tuple()
        return (
            str(game_context.get("phase", "")).strip().lower(),
            str(game_context.get("my_position", "")).strip().lower(),
            game_context.get("my_position_id"),
            bool(game_context.get("is_my_turn")),
            str(game_context.get("turn_indicator", "")).strip().lower(),
            str(game_context.get("last_played_by", "")).strip().lower(),
            last_played_sig,
            history_len,
            buttons_sig,
        )

    @staticmethod
    def _player_cn(player: str) -> str:
        labels = {
            "left": "左边玩家",
            "right": "右边玩家",
            "me": "我方",
        }
        return labels.get(str(player).strip().lower(), str(player))

    @staticmethod
    def _cards_action_text(cards: object) -> str:
        if isinstance(cards, list) and cards:
            return "出牌: " + " ".join(str(c) for c in cards)
        if isinstance(cards, tuple) and cards:
            return "出牌: " + " ".join(str(c) for c in cards)
        return "系统公示不出"

    def _log_recognition_state(self, recognized_data: Dict[str, Any]) -> None:
        """Log rival action observations at recognition layer for traceability."""
        if not isinstance(recognized_data, dict):
            return

        played_event = recognized_data.get("played_cards", {})
        if isinstance(played_event, dict):
            player = str(played_event.get("player", "")).strip().lower()
            cards = played_event.get("cards", [])
            cards_sig = tuple(str(c) for c in cards) if isinstance(cards, list) else tuple()
            event_sig = (player, cards_sig)
            if player in {"left", "right", "me"} and event_sig != self._last_played_event_sig:
                self._last_played_event_sig = event_sig
                if player in {"left", "right"}:
                    self.log_signal.emit(
                        "INFO",
                        f"[识别] {self._player_cn(player)}行动: {self._cards_action_text(cards)}",
                    )

        pass_players = recognized_data.get("system_pass_banner_players", [])
        rivals: Tuple[str, ...] = tuple()
        if isinstance(pass_players, list):
            rivals = tuple(sorted({str(p).strip().lower() for p in pass_players if str(p).strip().lower() in {"left", "right"}}))
        if rivals != self._last_pass_banner_sig:
            self._last_pass_banner_sig = rivals
            if rivals:
                names = "、".join(self._player_cn(p) for p in rivals)
                self.log_signal.emit("INFO", f"[识别] 系统公示不出: {names}")

        regions = recognized_data.get("played_cards_regions", {})
        if isinstance(regions, dict):
            left_cards = tuple(str(c) for c in regions.get("left", []) if str(c).strip())
            right_cards = tuple(str(c) for c in regions.get("right", []) if str(c).strip())
            region_sig = (left_cards, right_cards)
            if region_sig != self._last_region_cards_sig:
                self._last_region_cards_sig = region_sig
                if left_cards or right_cards:
                    left_text = " ".join(left_cards) if left_cards else "-"
                    right_text = " ".join(right_cards) if right_cards else "-"
                    self.log_signal.emit(
                        "INFO",
                        f"[识别] 对手出牌区快照: 左={left_text} | 右={right_text}",
                    )

        bottom_cards = recognized_data.get("landlord_bottom_cards", [])
        if isinstance(bottom_cards, list):
            bottom_sig = tuple(str(c) for c in bottom_cards if str(c).strip())
            if bottom_sig != self._last_bottom_cards_sig:
                self._last_bottom_cards_sig = bottom_sig
                if len(bottom_sig) == 3:
                    self.log_signal.emit("INFO", f"[识别] 地主三底牌: {' '.join(bottom_sig)}")
                elif bottom_sig:
                    self.log_signal.emit(
                        "WARN",
                        f"[识别] 地主底牌识别不完整({len(bottom_sig)}/3): {' '.join(bottom_sig)}",
                    )

    def _log_state_history_updates(self, game_context: Dict[str, Any]) -> None:
        """Log newly committed rival actions in state machine history."""
        history = game_context.get("played_history", [])
        if not isinstance(history, list):
            return

        if len(history) < self._last_history_logged_len:
            self._last_history_logged_len = 0
            self._last_played_event_sig = ("", tuple())
            self._last_pass_banner_sig = tuple()
            self._last_region_cards_sig = (tuple(), tuple())

        for item in history[self._last_history_logged_len :]:
            if not isinstance(item, dict):
                continue
            player = str(item.get("player", "")).strip().lower()
            if player not in {"left", "right"}:
                continue
            cards = item.get("cards", [])
            self.log_signal.emit(
                "INFO",
                f"[状态机] {self._player_cn(player)} -> {self._cards_action_text(cards)}",
            )
        self._last_history_logged_len = len(history)

    def _log_backend_input(self, backend_payload: Dict[str, Any]) -> None:
        """Log compact backend input focus to distinguish recognition vs transport issues."""
        history = backend_payload.get("played_history", [])
        tail: List[str] = []
        if isinstance(history, list):
            for item in history[-4:]:
                if not isinstance(item, dict):
                    continue
                player = str(item.get("player", "")).strip().lower()
                cards = item.get("cards", [])
                tail.append(f"{player}:{self._cards_action_text(cards)}")

        self.log_signal.emit(
            "INFO",
            "[后端入参] "
            f"last_played={backend_payload.get('last_played', [])} "
            f"last_by={backend_payload.get('last_played_by')} "
            f"pass_banner={backend_payload.get('system_pass_banner_players', [])} "
            f"history_tail={tail if tail else '-'}",
        )

    def _log_backend_output(self, decision: Dict[str, Any]) -> None:
        """Log backend decision debug fields for diagnosis."""
        if not isinstance(decision, dict):
            return
        action = str(decision.get("action", "")).strip().lower()
        cards = decision.get("cards", [])
        self.log_signal.emit("INFO", f"[后端输出] action={action} cards={cards}")

        debug = decision.get("debug", {})
        if isinstance(debug, dict):
            reason = debug.get("reason")
            rival_move = debug.get("rival_move")
            last_played = debug.get("last_played")
            last_played_by = debug.get("last_played_by")
            non_pass_actions = debug.get("non_pass_actions")
            self.log_signal.emit(
                "INFO",
                "[后端调试] "
                f"reason={reason} rival_move={rival_move} "
                f"last_played={last_played} by={last_played_by} "
                f"non_pass_actions={non_pass_actions}",
            )

    def _execute_decision(
        self,
        decision: Dict[str, Any],
        observed_state: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Execute the AI decision."""
        if not self.action_controller or not self.state_machine:
            return False

        action = decision.get("action")
        if action == "play":
            cards = decision.get("cards", [])
            success = self.action_controller.play_cards(cards, state=observed_state)
            if success and self.state_machine.get_current_phase() == GamePhase.PLAYING:
                self.state_machine.record_my_action("play", cards if isinstance(cards, list) else [])
            return success
        if action == "pass":
            if self.state_machine.get_current_phase() == GamePhase.CALLING:
                return self.action_controller.call_landlord(False, state=observed_state)
            success = self.action_controller.pass_turn(state=observed_state)
            if success and self.state_machine.get_current_phase() == GamePhase.PLAYING:
                self.state_machine.record_my_action("pass", [])
            return success
        if action == "call":
            return self.action_controller.call_landlord(
                decision.get("value", False),
                bid_level=decision.get("bid_level"),
                state=observed_state,
            )
        return False

    def _on_action_state_observed(self, state: Dict[str, Any]) -> None:
        """Keep preview responsive while action verification/click loops run."""
        screenshot = state.get("screenshot")
        if screenshot is None:
            return
        self._latest_preview_state = state
        self._latest_preview_image = screenshot
        self._latest_preview_ts = time.time()

        # Push state updates during action-time polling so InfoPanel action text
        # does not wait for the main loop to resume.
        if self.state_machine:
            self._update_state_from_recognition(
                state,
                emit_ui=True,
                log_history_updates=True,
                include_analysis=False,
            )

        if self._live_preview_enabled and self._preview_running:
            return

        now = time.time()
        if now - self._last_action_preview_ts < 0.08:
            return
        self._last_action_preview_ts = now
        self.preview_update_signal.emit(screenshot, state)

    def _loop_sleep(self, game_context: Optional[Dict[str, Any]]) -> None:
        phase = ""
        is_my_turn = False
        if isinstance(game_context, dict):
            phase = str(game_context.get("phase", "")).strip().lower()
            is_my_turn = bool(game_context.get("is_my_turn"))
        active = is_my_turn or phase in {"calling", "playing"}
        delay = self._loop_interval_active if active else self._loop_interval_idle
        if delay > 0:
            time.sleep(delay)

    def _log_action_failure_snapshot(self, action: Any, decision: Optional[Dict[str, Any]] = None) -> None:
        """Emit a compact post-failure state snapshot to UI logs."""
        if not self.recognizer:
            return
        mode = "verify"
        if str(action or "").strip().lower() == "play":
            mode = "verify_play"
        try:
            state = self.recognizer.get_current_state(mode=mode)
        except Exception:
            return

        buttons = state.get("buttons", [])
        if not isinstance(buttons, list):
            buttons = []
        hand = state.get("hand_cards", [])
        hand_count = len(hand) if isinstance(hand, list) else 0
        hand_cards = [str(c) for c in hand] if isinstance(hand, list) else []
        turn_indicator = state.get("turn_indicator")
        target_cards: List[str] = []
        if isinstance(decision, dict):
            cards = decision.get("cards", [])
            if isinstance(cards, list):
                target_cards = [str(c) for c in cards]
        self.log_signal.emit(
            "WARN",
            "[失败快照] "
            f"action={action} turn={turn_indicator} "
            f"buttons={buttons} hand_count={hand_count} "
            f"target={target_cards if target_cards else '-'} "
            f"hand={hand_cards if hand_cards else '-'}",
        )

    @pyqtSlot()
    def stop(self):
        self._stop_requested.set()
        self.running = False

    def request_stop(self) -> None:
        """Thread-safe immediate stop request from UI thread."""
        self._stop_requested.set()
        self.running = False

    @pyqtSlot(bool)
    def set_paused(self, paused: bool):
        self.paused = paused
        status = "暂停" if paused else "继续"
        self.log_signal.emit("INFO", f"流程已{status}")

    @pyqtSlot(bool)
    def set_safe_mode(self, enabled: bool):
        self.safe_mode = enabled
        status = "开启" if enabled else "关闭"
        self.log_signal.emit("INFO", f"安全模式已{status}")

    @pyqtSlot()
    def step_once(self):
        self.request_step = True
        self.log_signal.emit("INFO", "单步执行...")

    @pyqtSlot(bool)
    def set_single_game(self, enabled: bool):
        self.single_game = bool(enabled)
        if self.single_game:
            self.log_signal.emit("INFO", "单局模式已开启（本局结束后自动停止）")
        else:
            self.log_signal.emit("INFO", "单局模式已关闭（结算后自动点击继续游戏/开始游戏）")

