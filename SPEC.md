
斗地主自动化系统 - 详细设计文档
📋 目录
系统概述
技术架构
环境配置
核心模块设计
状态机设计
后端AI通信协议
关键代码实现
实施步骤
测试与调试
注意事项
1. 系统概述
1.1 项目目标
实现一个全自动斗地主游戏程序，能够：

自动识别游戏界面（手牌、场上牌、按钮等）
调用后端AI模型进行决策
自动执行操作（选牌、出牌、叫地主等）
1.2 技术选型总结
模块	选择方案	说明
窗口管理	自由等比例缩放	用户可调整窗口，强制保持16:9
识别架构	锚定+动态缩放	特征点锚定检测缩放比例
牌识别	模板匹配	预存53张牌模板
按钮识别	模板匹配	预存按钮图片模板
鼠标点击	PyAutoGUI	简单易用
1.3 系统架构图
┌─────────────────────────────────────────────────────────┐
│                    主控制器 (Main Controller)             │
│            协调所有模块，控制整体游戏流程                   │
└─────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ 窗口管理模块  │    │ 识别模块      │    │ 操作执行模块  │
│              │    │              │    │              │
│ - 捕获窗口    │───▶│ - 截图识别    │───▶│ - 鼠标点击    │
│ - 保持比例    │    │ - 状态提取    │    │ - 操作验证    │
│ - 检测缩放    │    │ - 特征锚定    │    │              │
└──────────────┘    └──────────────┘    └──────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │ 状态管理模块  │
                    │              │
                    │ - 游戏状态    │
                    │ - 状态机      │
                    └──────────────┘
                            │
                            ▼
                    ┌──────────────┐
                    │  AI决策模块   │
                    │              │
                    │ - 后端AI接口  │
                    │ - 决策转换    │
                    └──────────────┘
2. 技术架构
2.1 目录结构
landlord_automation/
│
├── main.py                      # 程序入口
├── config.json                  # 配置文件
├── requirements.txt             # 依赖列表
│
├── core/                        # 核心模块
│   ├── __init__.py
│   ├── window_manager.py        # 窗口管理
│   ├── recognizer.py            # 识别模块
│   ├── state_machine.py         # 状态机
│   ├── ai_interface.py          # AI接口
│   └── action_controller.py     # 操作执行
│
├── utils/                       # 工具模块
│   ├── __init__.py
│   ├── logger.py                # 日志工具
│   ├── image_utils.py           # 图像处理工具
│   └── config_loader.py         # 配置加载
│
├── templates/                   # 模板资源
│   ├── cards/                   # 扑克牌模板
│   │   ├── spade_A.png
│   │   ├── heart_2.png
│   │   └── ...                  # 53张牌
│   ├── buttons/                 # 按钮模板
│   │   ├── btn_play.png
│   │   ├── btn_pass.png
│   │   ├── btn_call_landlord.png
│   │   └── ...
│   └── anchors/                 # 锚点模板
│       └── game_logo.png
│
└── logs/                        # 日志目录
    └── debug_screenshots/       # 调试截图
2.2 数据流图
游戏窗口
    ↓ [截图]
窗口管理模块 → 截图数据
    ↓
识别模块 → 游戏状态数据
    ↓
状态管理模块 → 结构化状态
    ↓
AI决策模块 → 决策结果
    ↓
操作执行模块 → 执行操作
    ↓
游戏窗口 (状态改变)
3. 环境配置
3.1 requirements.txt
txt
# 图像处理
opencv-python==4.8.1.78
pillow==10.1.0

# Windows窗口控制
pywin32==306

# 鼠标控制
pyautogui==0.9.54

# HTTP请求（与AI后端通信）
requests==2.31.0

# 数据处理
numpy==1.24.3

# 配置文件
pyyaml==6.0.1
3.2 config.json 示例
json
{
  "window": {
    "game_window_name": "斗地主",
    "target_aspect_ratio": 1.7778,
    "base_width": 1280,
    "base_height": 720,
    "monitor_interval": 0.5
  },
  
  "recognition": {
    "anchor_template": "templates/anchors/game_logo.png",
    "match_threshold": 0.8,
    "card_aspect_ratio_min": 1.3,
    "card_aspect_ratio_max": 1.6
  },
  
  "ai_backend": {
    "endpoint": "http://localhost:5000/decide",
    "timeout": 5
  },
  
  "operation": {
    "click_delay_min": 0.1,
    "click_delay_max": 0.3,
    "random_offset": 3
  },
  
  "logging": {
    "level": "INFO",
    "save_screenshots": true,
    "screenshot_dir": "logs/debug_screenshots"
  }
}
4. 核心模块设计
4.1 窗口管理模块 (WindowManager)
职责：

查找并捕获游戏窗口
监控窗口大小，强制保持16:9比例
提供截图功能
检测窗口缩放比例
核心方法：

python
class WindowManager:
    def __init__(config)              # 初始化，加载配置
    def find_window()                 # 查找游戏窗口
    def capture_window()              # 截图
    def get_window_scale()            # 获取当前缩放比例
    def enforce_aspect_ratio()        # 强制保持比例
    def start_monitoring()            # 启动监控线程
4.2 识别模块 (Recognizer)
职责：

基于特征点锚定检测缩放
识别手牌、场上牌、按钮等
提取游戏状态
核心方法：

python
class Recognizer:
    def __init__(window_manager, config)
    def calibrate()                   # 校准（锚定）
    def recognize_hand_cards()        # 识别手牌
    def recognize_played_cards()      # 识别场上牌
    def recognize_buttons()           # 识别按钮
    def get_current_state()           # 获取完整状态
4.3 状态管理模块 (StateMachine)
职责：

维护游戏当前状态
状态转换逻辑
判断当前应该执行什么操作
核心方法：

python
class StateMachine:
    def __init__()
    def update_state(recognized_data) # 更新状态
    def get_current_phase()           # 获取当前阶段
    def should_take_action()          # 是否该我方操作
    def get_game_context()            # 获取游戏上下文
4.4 AI接口模块 (AIInterface)
职责：

与后端AI模型通信
数据格式转换
决策结果解析
核心方法：

python
class AIInterface:
    def __init__(endpoint, timeout)
    def decide(game_state)            # 请求AI决策
    def format_request(state)         # 格式化请求
    def parse_response(response)      # 解析响应
4.5 操作执行模块 (ActionController)
职责：

执行鼠标点击
选择并出牌
操作验证与重试
核心方法：

python
class ActionController:
    def __init__(window_manager, recognizer)
    def click_cards(card_positions)   # 点击选中牌
    def click_button(button_name)     # 点击按钮
    def play_cards(cards_to_play)     # 完整出牌流程
    def verify_action(expected)       # 验证操作结果
5. 状态机设计
5.1 游戏阶段定义
python
from enum import Enum

class GamePhase(Enum):
    """游戏阶段枚举"""
    WAITING = "waiting"               # 等待游戏开始
    CALLING = "calling"               # 叫地主阶段
    PLAYING = "playing"               # 出牌阶段
    GAME_OVER = "game_over"          # 游戏结束
    ERROR = "error"                  # 错误状态
```

### 5.2 状态转换图
```
    [WAITING]
       │
       ├─ 检测到"叫地主"按钮 ────▶ [CALLING]
       │                              │
       │                              ├─ 叫地主完成 ────▶ [PLAYING]
       │                              │                       │
       │                              └─ 不叫 ──────────────┘
       │
       └─ 直接进入出牌 ──────────────────────────────▶ [PLAYING]
                                                          │
                                                          ├─ 继续出牌 ──┐
                                                          │              │
                                                          ├─ 检测到结算 ─▶ [GAME_OVER]
                                                          │              │
                                                          └──────────────┘
5.3 状态机核心代码
python
class StateMachine:
    """游戏状态机"""
    
    def __init__(self):
        self.current_phase = GamePhase.WAITING
        self.my_position = None          # 我的位置：landlord/farmer
        self.my_hand = []                # 我的手牌
        self.played_cards_history = []   # 出牌历史
        self.current_turn = None         # 当前轮到谁
        self.last_played_cards = []      # 上家出的牌
        
    def update_state(self, recognized_data):
        """
        根据识别结果更新状态
        
        Args:
            recognized_data: 识别模块返回的数据
            {
                'hand_cards': [...],
                'played_cards': {...},
                'buttons': [...],
                'turn_indicator': 'my_turn'/'waiting'
            }
        """
        # 更新手牌
        self.my_hand = recognized_data.get('hand_cards', [])
        
        # 更新出牌历史
        if recognized_data.get('played_cards'):
            self._update_played_history(recognized_data['played_cards'])
        
        # 判断当前阶段
        self._update_phase(recognized_data)
        
        # 判断是否轮到我
        self.current_turn = recognized_data.get('turn_indicator')
        
    def _update_phase(self, data):
        """更新游戏阶段"""
        buttons = data.get('buttons', [])
        
        # 如果有"叫地主"按钮 → 叫地主阶段
        if 'call_landlord' in buttons:
            self.current_phase = GamePhase.CALLING
            
        # 如果有"出牌"/"不出"按钮 → 出牌阶段
        elif 'play' in buttons or 'pass' in buttons:
            self.current_phase = GamePhase.PLAYING
            
        # 如果检测到结算界面 → 游戏结束
        elif 'game_over' in buttons:
            self.current_phase = GamePhase.GAME_OVER
            
    def should_take_action(self):
        """判断是否该我方操作"""
        return (
            self.current_turn == 'my_turn' and 
            self.current_phase in [GamePhase.CALLING, GamePhase.PLAYING]
        )
        
    def get_game_context(self):
        """
        获取完整游戏上下文（用于AI决策）
        
        Returns:
            dict: 游戏上下文数据
        """
        return {
            'phase': self.current_phase.value,
            'my_position': self.my_position,
            'my_hand': self.my_hand,
            'played_history': self.played_cards_history,
            'last_played': self.last_played_cards,
            'is_my_turn': self.should_take_action()
        }
        
    def _update_played_history(self, played_cards):
        """更新出牌历史"""
        # 记录谁出了什么牌
        # played_cards 格式: {'player': 'left', 'cards': [...]}
        self.played_cards_history.append(played_cards)
        
        # 更新上家出的牌
        if played_cards.get('player') != 'me':
            self.last_played_cards = played_cards.get('cards', [])
6. 后端AI通信协议
6.1 请求格式
Endpoint: POST http://localhost:5000/decide

Request Body:

json
{
  "phase": "playing",
  "my_position": "landlord",
  "my_hand": [
    "3♠", "3♥", "4♦", "5♣", "6♠", "7♥", "8♦", 
    "9♣", "10♠", "J♥", "Q♦", "K♣", "A♠"
  ],
  "played_history": [
    {"player": "left", "cards": ["3♦", "3♣"]},
    {"player": "top", "cards": []},
    {"player": "me", "cards": ["4♠", "4♥"]}
  ],
  "last_played": ["4♠", "4♥"],
  "is_my_turn": true
}
6.2 响应格式
叫地主阶段:

json
{
  "action": "call",
  "value": true
}
或

json
{
  "action": "pass"
}
出牌阶段:

json
{
  "action": "play",
  "cards": ["5♠", "5♥", "5♦"]
}
或

json
{
  "action": "pass"
}
6.3 AI接口实现代码
python
import requests
import json
from typing import Dict, Any

class AIInterface:
    """AI后端接口"""
    
    def __init__(self, endpoint: str, timeout: int = 5):
        """
        初始化AI接口
        
        Args:
            endpoint: AI后端地址
            timeout: 请求超时时间（秒）
        """
        self.endpoint = endpoint
        self.timeout = timeout
        
    def decide(self, game_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        请求AI决策
        
        Args:
            game_state: 游戏状态（来自StateMachine.get_game_context()）
            
        Returns:
            dict: AI决策结果
            {
                'action': 'play'/'pass'/'call',
                'cards': [...],  # 如果是play
                'value': True/False  # 如果是call
            }
        """
        try:
            # 发送POST请求
            response = requests.post(
                self.endpoint,
                json=game_state,
                timeout=self.timeout,
                headers={'Content-Type': 'application/json'}
            )
            
            # 检查响应
            if response.status_code == 200:
                decision = response.json()
                return self._validate_decision(decision, game_state)
            else:
                raise Exception(f"AI返回错误状态码: {response.status_code}")
                
        except requests.Timeout:
            raise Exception("AI请求超时")
        except Exception as e:
            raise Exception(f"AI请求失败: {str(e)}")
            
    def _validate_decision(self, decision: Dict, state: Dict) -> Dict:
        """
        验证AI决策的合法性
        
        Args:
            decision: AI返回的决策
            state: 当前游戏状态
            
        Returns:
            dict: 验证后的决策
        """
        action = decision.get('action')
        
        # 验证action类型
        if action not in ['play', 'pass', 'call']:
            raise ValueError(f"无效的action: {action}")
            
        # 如果是出牌，验证牌是否在手牌中
        if action == 'play':
            cards = decision.get('cards', [])
            my_hand = state.get('my_hand', [])
            
            for card in cards:
                if card not in my_hand:
                    raise ValueError(f"要出的牌不在手牌中: {card}")
                    
        return decision
        
    def format_request(self, state: Dict) -> Dict:
        """
        格式化请求数据（如果AI需要特殊格式）
        
        Args:
            state: 游戏状态
            
        Returns:
            dict: 格式化后的请求数据
        """
        # 这里可以根据你的AI后端需要的格式进行转换
        # 例如：将牌面表示转换为数字编码
        
        return state  # 默认直接返回
7. 关键代码实现
7.1 窗口管理器完整实现
python
import win32gui
import win32ui
import win32con
import win32api
from PIL import Image
import threading
import time
import logging

class WindowManager:
    """游戏窗口管理器"""
    
    def __init__(self, config):
        """
        初始化窗口管理器
        
        Args:
            config: 配置字典
        """
        self.window_name = config['window']['game_window_name']
        self.target_ratio = config['window']['target_aspect_ratio']
        self.base_width = config['window']['base_width']
        self.base_height = config['window']['base_height']
        self.monitor_interval = config['window']['monitor_interval']
        
        self.hwnd = None
        self.current_scale = 1.0
        self.monitoring = False
        
        self.logger = logging.getLogger(__name__)
        
    def find_window(self) -> bool:
        """
        查找游戏窗口
        
        Returns:
            bool: 是否找到窗口
        """
        self.hwnd = win32gui.FindWindow(None, self.window_name)
        
        if not self.hwnd:
            self.logger.error(f"未找到窗口: {self.window_name}")
            return False
            
        self.logger.info(f"找到游戏窗口: {self.window_name}")
        return True
        
    def capture_window(self) -> Image.Image:
        """
        捕获窗口截图
        
        Returns:
            PIL.Image: 窗口截图
        """
        if not self.hwnd:
            raise Exception("窗口未初始化")
            
        # 获取窗口位置和大小
        rect = win32gui.GetWindowRect(self.hwnd)
        x, y = rect[0], rect[1]
        width = rect[2] - rect[0]
        height = rect[3] - rect[1]
        
        # 获取窗口DC
        hwndDC = win32gui.GetWindowDC(self.hwnd)
        mfcDC = win32ui.CreateDCFromHandle(hwndDC)
        saveDC = mfcDC.CreateCompatibleDC()
        
        # 创建bitmap
        saveBitMap = win32ui.CreateBitmap()
        saveBitMap.CreateCompatibleBitmap(mfcDC, width, height)
        saveDC.SelectObject(saveBitMap)
        
        # 截图
        saveDC.BitBlt((0, 0), (width, height), mfcDC, (0, 0), win32con.SRCCOPY)
        
        # 转换为PIL Image
        bmpinfo = saveBitMap.GetInfo()
        bmpstr = saveBitMap.GetBitmapBits(True)
        img = Image.frombuffer(
            'RGB',
            (bmpinfo['bmWidth'], bmpinfo['bmHeight']),
            bmpstr, 'raw', 'BGRX', 0, 1
        )
        
        # 清理资源
        win32gui.DeleteObject(saveBitMap.GetHandle())
        saveDC.DeleteDC()
        mfcDC.DeleteDC()
        win32gui.ReleaseDC(self.hwnd, hwndDC)
        
        return img
        
    def get_window_scale(self) -> float:
        """
        获取当前窗口缩放比例
        
        Returns:
            float: 缩放比例（相对于base_width）
        """
        if not self.hwnd:
            return 1.0
            
        rect = win32gui.GetWindowRect(self.hwnd)
        current_width = rect[2] - rect[0]
        
        self.current_scale = current_width / self.base_width
        return self.current_scale
        
    def enforce_aspect_ratio(self):
        """强制窗口保持目标宽高比"""
        if not self.hwnd:
            return
            
        rect = win32gui.GetWindowRect(self.hwnd)
        width = rect[2] - rect[0]
        height = rect[3] - rect[1]
        
        current_ratio = width / height if height > 0 else 0
        
        # 如果比例偏差超过5%，自动调整
        if abs(current_ratio - self.target_ratio) > 0.05:
            # 保持宽度，调整高度
            correct_height = int(width / self.target_ratio)
            
            win32gui.SetWindowPos(
                self.hwnd,
                None,
                rect[0], rect[1],
                width, correct_height,
                win32con.SWP_NOZORDER | win32con.SWP_SHOWWINDOW
            )
            
            self.logger.info(f"窗口比例已纠正: {width}x{correct_height}")
            
    def _monitor_loop(self):
        """监控循环（在独立线程中运行）"""
        while self.monitoring:
            try:
                self.enforce_aspect_ratio()
                time.sleep(self.monitor_interval)
            except Exception as e:
                self.logger.error(f"窗口监控错误: {e}")
                
    def start_monitoring(self):
        """启动窗口监控线程"""
        if self.monitoring:
            return
            
        self.monitoring = True
        monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        monitor_thread.start()
        self.logger.info("窗口监控已启动")
        
    def stop_monitoring(self):
        """停止窗口监控"""
        self.monitoring = False
        self.logger.info("窗口监控已停止")
7.2 识别器核心实现
python
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
import os

class Recognizer:
    """游戏识别器"""
    
    def __init__(self, window_manager, config):
        """
        初始化识别器
        
        Args:
            window_manager: WindowManager实例
            config: 配置字典
        """
        self.window_mgr = window_manager
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 基准区域定义（相对坐标，0-1之间）
        self.base_regions = {
            'my_cards': (0.15, 0.70, 0.85, 0.95),
            'left_cards': (0.05, 0.35, 0.30, 0.55),
            'top_cards': (0.35, 0.10, 0.65, 0.30),
            'buttons': (0.40, 0.80, 0.90, 0.95),
        }
        
        # 加载模板
        self.card_templates = self._load_card_templates()
        self.button_templates = self._load_button_templates()
        self.anchor_template = self._load_anchor_template()
        
        # 当前缩放比例（由锚定检测）
        self.current_scale = 1.0
        
    def _load_card_templates(self) -> Dict[str, np.ndarray]:
        """加载扑克牌模板"""
        templates = {}
        template_dir = 'templates/cards'
        
        # 花色和点数
        suits = ['spade', 'heart', 'diamond', 'club']
        ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']
        
        for suit in suits:
            for rank in ranks:
                filename = f"{suit}_{rank}.png"
                path = os.path.join(template_dir, filename)
                
                if os.path.exists(path):
                    img = cv2.imread(path)
                    card_name = f"{rank}{'♠' if suit=='spade' else '♥' if suit=='heart' else '♦' if suit=='diamond' else '♣'}"
                    templates[card_name] = img
                    
        # 加载大小王
        if os.path.exists(os.path.join(template_dir, 'joker_small.png')):
            templates['小王'] = cv2.imread(os.path.join(template_dir, 'joker_small.png'))
        if os.path.exists(os.path.join(template_dir, 'joker_big.png')):
            templates['大王'] = cv2.imread(os.path.join(template_dir, 'joker_big.png'))
            
        self.logger.info(f"加载了 {len(templates)} 个牌模板")
        return templates
        
    def _load_button_templates(self) -> Dict[str, np.ndarray]:
        """加载按钮模板"""
        templates = {}
        template_dir = 'templates/buttons'
        
        button_files = {
            'play': 'btn_play.png',
            'pass': 'btn_pass.png',
            'call_landlord': 'btn_call_landlord.png',
            'no_call': 'btn_no_call.png',
        }
        
        for name, filename in button_files.items():
            path = os.path.join(template_dir, filename)
            if os.path.exists(path):
                templates[name] = cv2.imread(path)
                
        self.logger.info(f"加载了 {len(templates)} 个按钮模板")
        return templates
        
    def _load_anchor_template(self) -> Optional[np.ndarray]:
        """加载锚点模板"""
        path = self.config['recognition']['anchor_template']
        if os.path.exists(path):
            return cv2.imread(path)
        return None
        
    def calibrate(self, screenshot: Image.Image) -> bool:
        """
        校准：使用特征点锚定检测缩放比例
        
        Args:
            screenshot: 窗口截图
            
        Returns:
            bool: 是否成功校准
        """
        if self.anchor_template is None:
            # 没有锚点模板，使用窗口大小计算
            self.current_scale = self.window_mgr.get_window_scale()
            self.logger.info(f"使用窗口大小计算缩放: {self.current_scale:.2f}x")
            return True
            
        # 转换为OpenCV格式
        img_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        
        # 特征点匹配
        orb = cv2.ORB_create()
        
        kp1, des1 = orb.detectAndCompute(self.anchor_template, None)
        kp2, des2 = orb.detectAndCompute(img_cv, None)
        
        if des1 is None or des2 is None:
            self.logger.warning("特征点检测失败，使用窗口大小")
            self.current_scale = self.window_mgr.get_window_scale()
            return True
            
        # 特征匹配
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)
        
        if len(matches) < 10:
            self.logger.warning("匹配点不足，使用窗口大小")
            self.current_scale = self.window_mgr.get_window_scale()
            return True
            
        # 计算缩放比例
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:10]])
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:10]])
        
        # 计算平均距离比例
        distances_src = np.linalg.norm(src_pts[1:] - src_pts[0], axis=1)
        distances_dst = np.linalg.norm(dst_pts[1:] - dst_pts[0], axis=1)
        
        scale_ratios = distances_dst / (distances_src + 1e-6)
        self.current_scale = np.median(scale_ratios)
        
        self.logger.info(f"锚点检测缩放: {self.current_scale:.2f}x")
        return True
        
    def _get_scaled_region(self, region_name: str, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """
        获取缩放后的区域坐标
        
        Args:
            region_name: 区域名称
            img_width: 图像宽度
            img_height: 图像高度
            
        Returns:
            tuple: (x1, y1, x2, y2)
        """
        base_region = self.base_regions[region_name]
        
        return (
            int(base_region[0] * img_width),
            int(base_region[1] * img_height),
            int(base_region[2] * img_width),
            int(base_region[3] * img_height)
        )
        
    def recognize_hand_cards(self, screenshot: Image.Image) -> List[Dict]:
        """
        识别手牌
        
        Args:
            screenshot: 窗口截图
            
        Returns:
            list: 手牌列表
            [
                {'value': '3♠', 'position': (x, y)},
                ...
            ]
        """
        # 转换为OpenCV格式
        img_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        h, w = img_cv.shape[:2]
        
        # 裁剪手牌区域
        x1, y1, x2, y2 = self._get_scaled_region('my_cards', w, h)
        card_region = img_cv[y1:y2, x1:x2]
        
        # 识别牌
        cards = []
        threshold = self.config['recognition']['match_threshold']
        
        # 缩放模板到当前尺寸
        scaled_templates = {}
        for card_name, template in self.card_templates.items():
            th, tw = template.shape[:2]
            new_w = int(tw * self.current_scale)
            new_h = int(th * self.current_scale)
            scaled_templates[card_name] = cv2.resize(template, (new_w, new_h))
            
        # 对每个模板进行匹配
        for card_name, template in scaled_templates.items():
            result = cv2.matchTemplate(card_region, template, cv2.TM_CCOEFF_NORMED)
            locations = np.where(result >= threshold)
            
            for pt in zip(*locations[::-1]):
                # 计算在原图中的坐标
                abs_x = x1 + pt[0] + template.shape[1] // 2
                abs_y = y1 + pt[1] + template.shape[0] // 2
                
                cards.append({
                    'value': card_name,
                    'position': (abs_x, abs_y),
                    'confidence': result[pt[1], pt[0]]
                })
                
        # 去重（如果同一位置匹配到多张牌，保留置信度最高的）
        cards = self._remove_duplicates(cards)
        
        # 按x坐标排序
        cards.sort(key=lambda c: c['position'][0])
        
        self.logger.info(f"识别到 {len(cards)} 张手牌")
        return cards
        
    def _remove_duplicates(self, cards: List[Dict], distance_threshold: int = 20) -> List[Dict]:
        """
        去除重复检测的牌
        
        Args:
            cards: 牌列表
            distance_threshold: 距离阈值（像素）
            
        Returns:
            list: 去重后的牌列表
        """
        if not cards:
            return []
            
        # 按置信度排序
        cards.sort(key=lambda c: c['confidence'], reverse=True)
        
        filtered = []
        for card in cards:
            # 检查是否与已选中的牌太接近
            too_close = False
            for selected in filtered:
                dist = np.linalg.norm(
                    np.array(card['position']) - np.array(selected['position'])
                )
                if dist < distance_threshold:
                    too_close = True
                    break
                    
            if not too_close:
                filtered.append(card)
                
        return filtered
        
    def recognize_buttons(self, screenshot: Image.Image) -> List[str]:
        """
        识别可见的按钮
        
        Args:
            screenshot: 窗口截图
            
        Returns:
            list: 按钮名称列表
        """
        img_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        h, w = img_cv.shape[:2]
        
        # 裁剪按钮区域
        x1, y1, x2, y2 = self._get_scaled_region('buttons', w, h)
        button_region = img_cv[y1:y2, x1:x2]
        
        visible_buttons = []
        threshold = self.config['recognition']['match_threshold']
        
        # 缩放按钮模板
        for btn_name, template in self.button_templates.items():
            th, tw = template.shape[:2]
            new_w = int(tw * self.current_scale)
            new_h = int(th * self.current_scale)
            scaled_template = cv2.resize(template, (new_w, new_h))
            
            # 模板匹配
            result = cv2.matchTemplate(button_region, scaled_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            
            if max_val >= threshold:
                visible_buttons.append(btn_name)
                self.logger.debug(f"检测到按钮: {btn_name} (置信度: {max_val:.2f})")
                
        return visible_buttons
        
    def get_current_state(self) -> Dict:
        """
        获取当前完整游戏状态
        
        Returns:
            dict: 游戏状态
        """
        # 截图
        screenshot = self.window_mgr.capture_window()
        
        # 校准（如果需要）
        self.calibrate(screenshot)
        
        # 识别各个部分
        hand_cards = self.recognize_hand_cards(screenshot)
        buttons = self.recognize_buttons(screenshot)
        
        # 判断是否轮到我（简单判断：如果有"出牌"或"不出"按钮）
        is_my_turn = 'play' in buttons or 'pass' in buttons
        
        return {
            'hand_cards': [c['value'] for c in hand_cards],
            'hand_cards_positions': hand_cards,  # 包含位置信息
            'buttons': buttons,
            'turn_indicator': 'my_turn' if is_my_turn else 'waiting',
            'screenshot': screenshot  # 保存截图用于调试
        }
7.3 操作控制器实现
python
import pyautogui
import time
import random
import logging
from typing import List, Dict

class ActionController:
    """操作执行控制器"""
    
    def __init__(self, window_manager, recognizer, config):
        """
        初始化操作控制器
        
        Args:
            window_manager: WindowManager实例
            recognizer: Recognizer实例
            config: 配置字典
        """
        self.window_mgr = window_manager
        self.recognizer = recognizer
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 点击参数
        self.delay_min = config['operation']['click_delay_min']
        self.delay_max = config['operation']['click_delay_max']
        self.random_offset = config['operation']['random_offset']
        
        # PyAutoGUI安全设置
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        
    def _get_screen_position(self, window_x: int, window_y: int) -> tuple:
        """
        将窗口内坐标转换为屏幕坐标
        
        Args:
            window_x: 窗口内x坐标
            window_y: 窗口内y坐标
            
        Returns:
            tuple: (screen_x, screen_y)
        """
        rect = win32gui.GetWindowRect(self.window_mgr.hwnd)
        screen_x = rect[0] + window_x
        screen_y = rect[1] + window_y
        return screen_x, screen_y
        
    def _click_position(self, x: int, y: int):
        """
        点击指定位置（模拟真人）
        
        Args:
            x: 屏幕x坐标
            y: 屏幕y坐标
        """
        # 添加随机偏移
        x += random.randint(-self.random_offset, self.random_offset)
        y += random.randint(-self.random_offset, self.random_offset)
        
        # 移动鼠标（带随机速度）
        duration = random.uniform(0.08, 0.15)
        pyautogui.moveTo(x, y, duration=duration)
        
        # 随机延迟
        time.sleep(random.uniform(0.03, 0.08))
        
        # 点击
        pyautogui.click()
        
        # 点击后延迟
        time.sleep(random.uniform(0.05, 0.12))
        
    def click_cards(self, card_positions: List[Dict]):
        """
        点击选中多张牌
        
        Args:
            card_positions: 牌的位置列表
            [
                {'value': '3♠', 'position': (x, y)},
                ...
            ]
        """
        self.logger.info(f"准备选中 {len(card_positions)} 张牌")
        
        for i, card in enumerate(card_positions):
            window_x, window_y = card['position']
            screen_x, screen_y = self._get_screen_position(window_x, window_y)
            
            self.logger.debug(f"选择第{i+1}张牌: {card['value']} at ({screen_x}, {screen_y})")
            self._click_position(screen_x, screen_y)
            
            # 等待选中动画
            time.sleep(0.15)
            
    def click_button(self, button_name: str, retry: int = 3) -> bool:
        """
        点击按钮
        
        Args:
            button_name: 按钮名称
            retry: 重试次数
            
        Returns:
            bool: 是否成功点击
        """
        for attempt in range(retry):
            try:
                # 重新截图识别按钮位置
                screenshot = self.window_mgr.capture_window()
                img_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
                h, w = img_cv.shape[:2]
                
                # 获取按钮区域
                x1, y1, x2, y2 = self.recognizer._get_scaled_region('buttons', w, h)
                button_region = img_cv[y1:y2, x1:x2]
                
                # 查找按钮
                template = self.recognizer.button_templates.get(button_name)
                if template is None:
                    self.logger.error(f"未找到按钮模板: {button_name}")
                    return False
                    
                # 缩放模板
                th, tw = template.shape[:2]
                new_w = int(tw * self.recognizer.current_scale)
                new_h = int(th * self.recognizer.current_scale)
                scaled_template = cv2.resize(template, (new_w, new_h))
                
                # 匹配
                result = cv2.matchTemplate(button_region, scaled_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                
                threshold = self.config['recognition']['match_threshold']
                
                if max_val >= threshold:
                    # 计算按钮中心位置
                    btn_x = x1 + max_loc[0] + new_w // 2
                    btn_y = y1 + max_loc[1] + new_h // 2
                    
                    # 转换为屏幕坐标并点击
                    screen_x, screen_y = self._get_screen_position(btn_x, btn_y)
                    
                    self.logger.info(f"点击按钮: {button_name} at ({screen_x}, {screen_y})")
                    self._click_position(screen_x, screen_y)
                    
                    return True
                else:
                    self.logger.warning(f"按钮匹配度不足: {button_name} ({max_val:.2f})")
                    
            except Exception as e:
                self.logger.error(f"点击按钮失败: {e}")
                
            # 重试前等待
            if attempt < retry - 1:
                time.sleep(0.5)
                
        return False
        
    def play_cards(self, cards_to_play: List[str]) -> bool:
        """
        完整的出牌流程
        
        Args:
            cards_to_play: 要出的牌列表 ['3♠', '3♥', '3♦']
            
        Returns:
            bool: 是否成功出牌
        """
        self.logger.info(f"执行出牌: {cards_to_play}")
        
        try:
            # 1. 获取当前状态（包含牌的位置）
            state = self.recognizer.get_current_state()
            all_cards = state['hand_cards_positions']
            
            # 2. 匹配要出的牌
            cards_to_click = []
            cards_to_play_copy = cards_to_play.copy()
            
            for card in all_cards:
                if card['value'] in cards_to_play_copy:
                    cards_to_click.append(card)
                    cards_to_play_copy.remove(card['value'])
                    
                if len(cards_to_play_copy) == 0:
                    break
                    
            # 3. 检查是否找到所有牌
            if len(cards_to_click) != len(cards_to_play):
                self.logger.error(f"未找到所有要出的牌: 需要{len(cards_to_play)}张，找到{len(cards_to_click)}张")
                return False
                
            # 4. 依次点击选中牌
            self.click_cards(cards_to_click)
            
            # 5. 等待选中完成
            time.sleep(0.3)
            
            # 6. 点击"出牌"按钮
            success = self.click_button('play')
            
            if success:
                self.logger.info("出牌成功")
            else:
                self.logger.error("出牌失败：未能点击出牌按钮")
                
            return success
            
        except Exception as e:
            self.logger.error(f"出牌过程出错: {e}")
            return False
            
    def pass_turn(self) -> bool:
        """
        不出（过）
        
        Returns:
            bool: 是否成功
        """
        self.logger.info("执行：不出")
        return self.click_button('pass')
        
    def call_landlord(self, should_call: bool) -> bool:
        """
        叫地主或不叫
        
        Args:
            should_call: True=叫地主, False=不叫
            
        Returns:
            bool: 是否成功
        """
        button_name = 'call_landlord' if should_call else 'no_call'
        self.logger.info(f"执行: {'叫地主' if should_call else '不叫'}")
        return self.click_button(button_name)
7.4 主控制器实现
python
import logging
import time
from typing import Optional

class MainController:
    """主控制器 - 协调所有模块"""
    
    def __init__(self, config):
        """
        初始化主控制器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 初始化各个模块
        self.window_mgr = WindowManager(config)
        self.recognizer = Recognizer(self.window_mgr, config)
        self.state_machine = StateMachine()
        self.ai_interface = AIInterface(
            config['ai_backend']['endpoint'],
            config['ai_backend']['timeout']
        )
        self.action_controller = ActionController(
            self.window_mgr,
            self.recognizer,
            config
        )
        
        self.running = False
        
    def initialize(self) -> bool:
        """
        初始化系统
        
        Returns:
            bool: 是否成功初始化
        """
        self.logger.info("=" * 50)
        self.logger.info("斗地主自动化系统启动")
        self.logger.info("=" * 50)
        
        # 1. 查找游戏窗口
        self.logger.info("步骤1: 查找游戏窗口...")
        if not self.window_mgr.find_window():
            self.logger.error("初始化失败：未找到游戏窗口")
            return False
            
        # 2. 启动窗口监控（保持16:9比例）
        self.logger.info("步骤2: 启动窗口监控...")
        self.window_mgr.start_monitoring()
        
        # 3. 初始校准
        self.logger.info("步骤3: 初始校准...")
        screenshot = self.window_mgr.capture_window()
        if not self.recognizer.calibrate(screenshot):
            self.logger.error("初始化失败：校准失败")
            return False
            
        self.logger.info("初始化完成！")
        return True
        
    def run(self):
        """主循环"""
        self.running = True
        
        self.logger.info("开始游戏循环...")
        
        while self.running:
            try:
                # 1. 识别当前游戏状态
                recognized_data = self.recognizer.get_current_state()
                
                # 2. 更新状态机
                self.state_machine.update_state(recognized_data)
                
                # 3. 判断是否需要操作
                if not self.state_machine.should_take_action():
                    # 不是我的回合，等待
                    time.sleep(0.5)
                    continue
                    
                # 4. 获取游戏上下文
                game_context = self.state_machine.get_game_context()
                
                self.logger.info(f"当前阶段: {game_context['phase']}")
                self.logger.info(f"我的手牌: {game_context['my_hand']}")
                
                # 5. 请求AI决策
                self.logger.info("请求AI决策...")
                try:
                    decision = self.ai_interface.decide(game_context)
                    self.logger.info(f"AI决策: {decision}")
                except Exception as e:
                    self.logger.error(f"AI决策失败: {e}")
                    time.sleep(1)
                    continue
                    
                # 6. 执行决策
                success = self._execute_decision(decision)
                
                if success:
                    self.logger.info("操作执行成功")
                else:
                    self.logger.warning("操作执行失败")
                    
                # 7. 等待一段时间后继续
                time.sleep(1)
                
            except KeyboardInterrupt:
                self.logger.info("用户中断")
                break
            except Exception as e:
                self.logger.error(f"主循环错误: {e}", exc_info=True)
                time.sleep(1)
                
        self.cleanup()
        
    def _execute_decision(self, decision: dict) -> bool:
        """
        执行AI决策
        
        Args:
            decision: AI决策结果
            
        Returns:
            bool: 是否成功
        """
        action = decision.get('action')
        
        if action == 'play':
            # 出牌
            cards = decision.get('cards', [])
            return self.action_controller.play_cards(cards)
            
        elif action == 'pass':
            # 不出
            return self.action_controller.pass_turn()
            
        elif action == 'call':
            # 叫地主
            should_call = decision.get('value', False)
            return self.action_controller.call_landlord(should_call)
            
        else:
            self.logger.error(f"未知的操作类型: {action}")
            return False
            
    def cleanup(self):
        """清理资源"""
        self.logger.info("清理资源...")
        self.running = False
        self.window_mgr.stop_monitoring()
        self.logger.info("系统已停止")
7.5 程序入口 (main.py)
python
import json
import logging
import sys
from utils.logger import setup_logger
from core.window_manager import WindowManager
from core.recognizer import Recognizer
from core.state_machine import StateMachine
from core.ai_interface import AIInterface
from core.action_controller import ActionController

class MainController:
    # ... (上面的MainController代码)
    pass

def load_config(config_path='config.json'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    """主函数"""
    # 加载配置
    config = load_config()
    
    # 设置日志
    logger = setup_logger(config['logging'])
    
    try:
        # 创建主控制器
        controller = MainController(config)
        
        # 初始化
        if not controller.initialize():
            logger.error("初始化失败，程序退出")
            sys.exit(1)
            
        # 运行
        controller.run()
        
    except Exception as e:
        logger.error(f"程序异常: {e}", exc_info=True)
        sys.exit(1)

if __name__ == '__main__':
    main()
8. 实施步骤
8.1 准备工作
第1步：环境搭建

bash
# 创建项目目录
mkdir landlord_automation
cd landlord_automation

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
第2步：采集模板

打开斗地主游戏，调整窗口为 1280x720
截取53张扑克牌图片，保存到 templates/cards/
命名格式：spade_A.png, heart_2.png 等
截取按钮图片，保存到 templates/buttons/
btn_play.png, btn_pass.png 等
截取一个稳定的锚点（如游戏logo），保存到 templates/anchors/game_logo.png
第3步：配置文件

修改 config.json 中的窗口名称、AI后端地址等
8.2 开发顺序
阶段1：基础框架（1-2天）

实现 WindowManager（窗口捕获）
测试截图功能
实现比例监控功能
阶段2：识别模块（2-3天）

实现模板加载
实现手牌识别
实现按钮识别
实现锚点校准
测试识别准确率
阶段3：状态机（1天）

实现状态定义
实现状态转换逻辑
测试状态识别
阶段4：AI接口（1天）

定义通信协议
实现请求/响应处理
测试与后端AI通信
阶段5：操作执行（1-2天）

实现鼠标点击
实现出牌流程
测试操作准确性
阶段6：主控制器（1天）

整合所有模块
实现主循环
添加错误处理
阶段7：测试与优化（2-3天）

完整流程测试
性能优化
错误处理完善
8.3 调试建议
调试工具：

python
# 在 utils/logger.py 中实现
def save_debug_screenshot(img, name):
    """保存调试截图"""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"logs/debug_screenshots/{name}_{timestamp}.png"
    img.save(filename)
关键调试点：

每次识别后保存截图
标注识别到的牌和按钮位置
记录每次AI决策和执行结果
9. 测试与调试
9.1 单元测试
测试窗口捕获：

python
def test_window_capture():
    config = load_config()
    wm = WindowManager(config)
    assert wm.find_window()
    img = wm.capture_window()
    assert img is not None
    img.save('test_capture.png')
测试识别：

python
def test_card_recognition():
    # 使用预先保存的测试截图
    test_img = Image.open('test_data/test_screenshot.png')
    recognizer = Recognizer(window_mgr, config)
    cards = recognizer.recognize_hand_cards(test_img)
    
    # 验证识别结果
    assert len(cards) > 0
    print(f"识别到 {len(cards)} 张牌: {[c['value'] for c in cards]}")
```

### 9.2 集成测试

**完整流程测试**：
1. 启动游戏
2. 运行程序
3. 观察是否正确识别和操作
4. 检查日志文件

### 9.3 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|---------|---------|
| 找不到窗口 | 窗口名称不对 | 检查config.json中的window_name |
| 识别不到牌 | 模板不匹配 | 重新截取模板，检查缩放比例 |
| 点击位置不对 | 坐标转换错误 | 检查窗口位置计算 |
| AI请求失败 | 后端未启动 | 检查AI服务是否运行 |
| 操作太快 | 延迟设置太小 | 增大delay参数 |

---

## 10. 注意事项

### 10.1 性能优化

1. **识别频率**：不需要每帧都识别，0.5-1秒一次即可
2. **模板缓存**：只在启动时加载一次模板
3. **区域裁剪**：只识别必要的区域，不要全图匹配
4. **缩放缓存**：缩放后的模板可以缓存

### 10.2 鲁棒性

1. **重试机制**：关键操作失败后自动重试
2. **异常恢复**：识别失败不要崩溃，记录日志继续
3. **状态验证**：每次操作后验证是否成功

### 10.3 安全性

1. **PyAutoGUI FAILSAFE**：鼠标移到屏幕角落可紧急停止
2. **日志记录**：记录所有操作便于排查问题
3. **用户确认**：首次运行时提示用户确认

### 10.4 扩展性

预留接口便于后续扩展：
- 支持不同的斗地主游戏
- 支持多种AI模型切换
- 添加统计功能（胜率、场次等）

---

## 附录

### A. 完整的文件清单
```
landlord_automation/
├── main.py                          # ✅ 程序入口
├── config.json                      # ✅ 配置文件
├── requirements.txt                 # ✅ 依赖列表
├── core/
│   ├── __init__.py
│   ├── window_manager.py            # ✅ 窗口管理（完整代码已提供）
│   ├── recognizer.py                # ✅ 识别模块（完整代码已提供）
│   ├── state_machine.py             # ✅ 状态机（完整代码已提供）
│   ├── ai_interface.py              # ✅ AI接口（完整代码已提供）
│   └── action_controller.py         # ✅ 操作控制（完整代码已提供）
├── utils/
│   ├── __init__.py
│   ├── logger.py                    # ⚠️ 需要实现
│   └── image_utils.py               # ⚠️ 需要实现（可选）
├── templates/
│   ├── cards/                       # ⚠️ 需要手动采集
│   ├── buttons/                     # ⚠️ 需要手动采集
│   └── anchors/                     # ⚠️ 需要手动采集
└── logs/
B. utils/logger.py 实现示例
python
import logging
import os
from datetime import datetime

def setup_logger(config):
    """设置日志系统"""
    
    # 创建日志目录
    os.makedirs('logs', exist_ok=True)
    os.makedirs('logs/debug_screenshots', exist_ok=True)
    
    # 配置日志
    log_level = getattr(logging, config['level'])
    
    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 文件处理器
    log_file = f"logs/app_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # 配置根logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return root_logger
总结
这份文档提供了：

✅ 完整的系统架构设计
✅ 所有核心模块的详细代码实现
✅ 状态机的完整逻辑
✅ 后端AI通信协议定义
✅ 详细的实施步骤
✅ 测试和调试指南