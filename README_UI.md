
# 斗地主自动化控制台 UI 使用说明

## 概览
本项目新增了基于 PyQt5 的图形化控制台，提供非阻塞的自动化流程控制、实时状态监控和配置管理。

## 启动方式
在项目根目录下运行：
```bash
python ui/app.py
```

## 功能特性

### 1. 顶部控制栏
- **启动 (Start)**: 初始化核心组件并开始自动化循环。
- **暂停 (Pause)**: 暂时挂起自动化流程（不影响后台线程）。
- **单步 (Step)**: 在暂停状态下，手动执行一次“感知-决策-行动”循环。
- **停止 (Stop)**: 终止自动化流程并释放资源。
- **安全模式 (Dry-Run)**: 勾选后，AI 只进行决策分析，**不会** 发送鼠标点击指令。

### 2. 核心视图
- **实时预览 (Left)**: 显示游戏窗口的实时捕捉画面。
  - 支持叠加显示识别区域（手牌、出牌、按钮位置）。
- **状态面板 (Right-Top)**:
  - **当前阶段**: Waiting / Calling / Playing / GameOver
  - **身份**: Landlord / Farmer
  - **手牌**: 实时识别到的手牌内容
  - **AI决策**: 最近一次 AI 的出牌建议
- **日志控制台 (Right-Bottom)**:
  - 实时滚动显示 INFO / WARN / ERROR 日志。
  - 不同级别日志颜色区分。

### 3. 工具菜单 (Tools)
- **运行模板检查**: 执行 `check_templates.py` 验证模板完整性。
- **运行项目自检**: 执行 `scripts/project_self_check.py` 检查环境。
- **区域校准**: 打开 `scripts/region_calibrator.py` 进行 ROI 校准。
- **应用校准**: 将校准结果应用到配置。

### 4. 设置菜单 (Settings)
- **编辑配置**: 直接修改 `config.json` 中的关键参数（窗口名、识别阈值等），保存后需重启生效。

## 依赖
- Ensure `PyQt5` is installed: `pip install PyQt5` (已包含在 `requirements.txt`)。
