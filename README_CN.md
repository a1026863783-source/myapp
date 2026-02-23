# 斗地主自动化AI助手 (DDZ-Auto-Bot)

![Project Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Python Version](https://img.shields.io/badge/Python-3.7%2B-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20WSL-lightgrey)

本项目是一个高性能、模块化、带现代图形界面的 **斗地主自动化AI助手**。它通过计算机视觉感知游戏画面，结合内置的状态机调度流程，最终将当前牌局发送至远端（基于 PerfectDou / AlphaDou 改进版）以获取最优出牌/叫发策略，并无缝使用 Win32 API 执行自动模拟点击。

---

## ✨ 核心能力与特性 (Key Capabilities)

- 👁️ **健壮的视觉感知系统**:
  - **多引擎支持**: 内置 Template（传统模板匹配）, KNN, CNN, YOLO 等多种卡牌与目标检测引擎可供选择。
  - **精细化控制**: 应对复杂背景干扰的动态 ROI 缩放、区域颜色判定，以及特殊牌（大小王）的精准消歧体系。
- 🧠 **混合AI决策层**:
  - **PerfectDou**: 用于打牌阶段的强力出牌动作求解引擎。
  - **AlphaDou集成**: 提供科学、动态的叫地主/抢地主竞价逻辑（Bidding Model）。
  - 支持将 AI Server 部署在 Linux/WSL 环境，客户端仅运行于 Windows 游戏环境，实现资源与环境隔离。
- 🎮 **真正的“无感”自动化**:
  - **Win32 消息流操控**: 鼠标点击动作直接发送至目标窗口底层的消息队列，**不会抢占物理系统光标**，你可以在挂机的同时正常使用电脑办公！
- 🖥️ **现代化控制台 (UI面板)**:
  - 基于 PyQt5 打造悬浮状态面板，实时追踪剩余牌池、出牌预演日志，并具备启停/单步调试的热切控制能力。

---

## 📂 代码架构与目录指南 (Directory Overview)

整个项目设计遵循高内聚低耦合原则，主要模块划分与**核心源码注释**如下：

### 1. `core/` (游戏核心逻辑控制)
整个自动化的“大脑”与调度中枢。
- **`recognizer.py`**: 【入口识别与场控】负责调度各种识别引擎，提取截图中双方出牌、按钮、手牌，并生成“当前状态快照”（`get_current_state` 方法是视觉核心编排）。
- **`cnn_engine.py` / `knn_engine.py` / `yolo_engine.py`**: 分离出的具体深度学习或启发式计算机视觉子引擎。
- **`state_machine.py`**: 【状态机】追踪游戏进程（大厅等待、选座位、叫分、出牌、结算），防止时序错乱。
- **`action_controller.py`**: 【动作执行器】接收到AI的决策后，负责通过增量点击的方式模拟选牌、出牌或点击交互按钮。包含牌面对齐和容错验证逻辑。
- **`window_manager.py`**: 【系统层桥接】利用 Win32 API 精确截图与发送静默点击指令。
- **`ai_interface.py`**: 【AI服务通信层】与后端 AI Server（HTTP 等方式）通信获取决策。

### 2. `ui/` (人机交互控制面板)
桌面可视化系统构建。
- **`main_window.py`**: 包含主要 UI 布局与卡片面板定义，悬浮及主控界面入口。
- **`controller_worker.py`**: 连接 UI 事件循环与后台 `core/` 工作流的异步或后台线程调度器（Worker Thread），维持 UI 流畅不卡顿。

### 3. `backend/` (服务端计算)
提供AI的数学推导与最优解服务。
- **`perfectdou_server.py`**: [Flask Web Server] 包装模型预测输出，接收前端状态，进行牌局求解并返回 payload 给客户端。

### 4. `utils/` (基础工具库)
- 包含通用的日志设施 (logging)、性能评测装饰器 (performance timer) 和基础字典转换等辅助方法。

---

## 🧰 配套工具箱 (Development Tools & Scripts)

为了项目训练和自适应维护，提供了详尽的工具链套件，位于 `scripts/` 与 `tools/`。

| 脚本名称 | 用途概述 (What it does) | 适用场景 |
|----------|-----------------------|---------|
| `scripts/project_self_check.py` | 运行一键式静态配置审计、核心依赖单元测试与后端健康检查 (Smoke Check)。 | 测试与环境验证 |
| `scripts/template_capture_assistant.py` | 半自动切片助手，用于在屏幕画面发生变化时提取 UI 按钮、手牌的新基准模板文件。 | 界面UI变动适配 |
| `scripts/train_cnn.py` <br> `scripts/train_project_yolo.py` | 深度学习一键训练脚本。在收集完图片切片后训练对应的图像识别小模型。 | AI推理能力增强 |
| `scripts/region_calibrator.py` <br> `scripts/roi_debug_viewer.py` | 视觉识别 ROI (Region of Interest) 的边界标定、调试覆盖率及重叠展示工具。 | 分辨率匹配调优 |
| `tools/knn_collector.py` <br> `tools/train_bottom_cnn.py` | （专用打标）专门用于提取手牌/底牌背景，过滤环境噪声，制作并拟合近邻色彩或CNN权重模型。 | 模型定制微调 |
| `scripts/run_perfectdou_backend_wsl.sh` | 方便在原生 Windows 上的 WSL 下一键拉起后端 AI 推理服。 | 开发运维便捷部署

---

## 🚀 快速开始 (Quick Start)

**1. 初始化环境**
```bash
# 核心视觉及UI依赖 (Windows)
pip install -r requirements.txt
```

**2. 启动 AI 大脑 (推荐在 WSL 或 Linux)**
```bash
./scripts/run_perfectdou_backend_wsl.sh
# 或纯 python 执行 backend/perfectdou_server.py
```

**3. 拉起控制台及自动化 (Windows)**
你可以双击 `run_ui.bat` 或者利用一键全开命令：
```bash
./one_click_start_full.bat
```

> **注意事项**: 
> *首次运行确保系统分辨率与 Config 或模板相匹配，如遇未能识别情况，请执行 `python scripts/region_calibrator.py` 对游戏窗口坐标进行对齐。*

---

## 🤝 开源协议与贡献
欢迎任何提交改进建议！请参阅相关 Issue 并提交 Pull Request。这不仅是一个打牌脚本，更是一个绝佳的学习游戏自动化、多模态感知识别、以及 Python UI 构架体系的工程范例。
