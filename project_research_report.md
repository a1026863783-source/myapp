# 斗地主自动化项目 — 深入调研报告

## 项目概况

| 维度 | 数据 |
|------|------|
| 核心代码 | `core/` 6 模块 ~4600 行 |
| 后端 | `backend/` 2 模块 ~800 行 |
| UI | `ui/` 6 文件 + 6 widgets ~2500 行 |
| 工具 | `utils/` 4 模块、`scripts/` 8 脚本 |
| 测试 | 8 文件 / 72 用例 |
| 配置 | `config.json` 236 个字段 |
| 文档 | `SPEC.md` 1668 行 |

架构清晰：**感知 → 状态管理 → AI 决策 → 操作执行**  四阶段循环，模块职责分明。总体而言是质量不错的工程项目。下面聚焦 **最值得改进的方面** 按优先级排列。

---

## 🔴 P0 — 对可维护性影响最大

### 1. `recognizer.py` 急需拆分（2058 行 / 53 方法）

这是整个项目最大的文件。它承担了太多职责：

- 模板加载（~6 个方法）
- 缩放 / 校准逻辑（~8 个方法）
- 多尺度模板匹配（~10 个方法）
- Joker 特判与按钮冲突消歧（~6 个方法）
- 区域识别编排（`get_current_state` 180 行）
- 缓存/节流管理
- KNN 引擎委派

> [!IMPORTANT]
> 建议拆分为至少 3 个文件：
> - `recognizer_core.py` — 公共接口 + `get_current_state` 编排
> - `template_matcher.py` — 模板加载 + 多尺度匹配算法
> - `button_resolver.py` — 按钮检测 + 冲突消歧

### 2. `action_controller.py` 过大（1192 行 / 50 方法）

- 卡牌选择逻辑 / 增量选择策略 / 验证逻辑混在一个类中
- 建议拆出 `card_selector.py`（卡牌点击/toggle/去重）和 `action_verifier.py`（操作验证轮询）

### 3. `controller_worker.py` 过大（1085 行 / 41 方法）

UI 层最大文件，混合了：
- 游戏主循环编排
- 叫分分析（AlphaDou 适配）
- 日志格式化
- 决策归一化
- 牌值映射

建议将**非 UI 的通用**逻辑（牌值映射、payload 构建、日志格式化）下沉到 `core/` 或 `utils/`。

---

## 🟠 P1 — 对健壮性 / 效率有显著影响

### 4. `config.json` 缺少 Schema 校验

236 个字段全靠 `dict.get()` 散落读取，没有集中校验。
- 拼错字段名不会报错，只会静默使用默认值
- 建议引入 `pydantic` 或 `dataclasses` 做一个 `Config` 类，在启动时统一校验并提供 IDE 补全

### 5. 识别层频繁 PIL↔OpenCV 转换

`_to_cv()` 在每次 `recognize_*` 方法调用时执行 `np.array(screenshot)` + `cv2.cvtColor(...)`，而 `get_current_state` 中调用多达 5-6 次。这意味着**同一张截图被转换了 5-6 次**。

直接在 `get_current_state` 入口处转换一次，传入 `img_cv` 给后续方法。

### 6. SPEC.md 与实际代码严重偏差

- SPEC 中还在引用 `pyautogui`（实际已改用 Win32 消息发送）
- 牌面格式描述（`3♠` 等花色格式）与实际实现（rank-only `"3"` `"J"` `"大王"`）完全不同
- 配置示例比实际少 200 多个字段

建议要么**更新 SPEC** 反映当前状态，要么**删掉并用 README 替代**以避免误导。

### 7. 模板匹配性能

`_match_templates_in_region` 核心循环对每个 template × 每个 scale 候选都做一次 `cv2.matchTemplate`，无批量优化。对于手牌区（14+ 种牌 ×多个 scale）：

- 可考虑先做快速 **motion gate**（已有但默认关闭）或帧差检测跳过静止帧
- 可考虑对 scale 做二分搜索而非遍历

---

## 🟡 P2 — 代码质量提升

### 8. 测试覆盖不均衡

| 模块 | 测试文件 | 用例数 | 覆盖评估 |
|------|----------|--------|----------|
| recognizer | test_recognizer.py | ~20 | ⬛⬛⬛⬜⬜ 中等（多为边界 case） |
| action_controller | test_action_controller.py | ~10 | ⬛⬛⬜⬜⬜ 偏低 |
| state_machine | test_state_machine.py | ~15 | ⬛⬛⬛⬛⬜ 较好 |
| **controller_worker** | ❌ 无 | 0 | ⬜⬜⬜⬜⬜ 缺失 |
| **perfectdou_server** | ❌ 无 | 0 | ⬜⬜⬜⬜⬜ 缺失 |

`controller_worker.py` 是主循环的真正入口，但完全没测试。建议至少为 `_normalize_decision_for_buttons`、`_try_fast_local_decision`、`_build_backend_payload` 补上单元测试。

### 9. 类型标注不一致

- `recognizer.py` init 拿的是 `dict`，运行时全靠 `.get()`
- `action_controller.py` 多处用 `Optional[Dict[str, Any]]` 但内部未做 `None` check
- PyQt5 类型存根导致 ~300 个 lint 警告

建议至少对 `core/` 下的 6 个模块做一遍类型标注清理，配合 pyright 严格模式逐步收敛。

### 10. 日志与错误处理

- 异常大量用 `except Exception` 通杀，缺少分类恢复
- 部分 warning 日志会在每帧重复输出（如 "无按钮模板"），虽然有 `_warned_` 标志但不够统一
- 建议建立日志层级规范（DEBUG/INFO/WARN/ERROR 各对应什么场景）

---

## 🟢 P3 — 锦上添花

### 11. 配置热更新

当前需要重启才能生效配置变更。如果能支持运行中最小化热更新（至少 `operation` 和 `recognition` 的阈值参数），可以大幅提升调参效率。

### 12. 数据集管理

`dataset/` 和 `templates/` 目录下的资源文件没有版本管理约定。建议加一个 `templates/version.json` 标记模板版本，避免更新客户端后旧模板导致识别偏差。

### 13. 依赖隔离

`backend/perfectdou_server.py` 在文件头部硬性 `sys.path.insert` 来加载 PerfectDou 模块。如果以后换模型或多模型切后端，会比较脆弱。可考虑用进程隔离或 `importlib` 动态加载。

---

## 推荐行动排序

| 优先级 | 项目 | 预估工作量 | 收益 |
|--------|------|-----------|------|
| 1 | 拆分 `recognizer.py` | 2-3h | 可维护性大幅提升 |
| 2 | Config Schema 校验 | 1-2h | 消除配置隐患 |
| 3 | PIL→CV 转换优化 | 30m | 主循环帧率直接提升 |
| 4 | 更新/清理 SPEC.md | 1h | 减少文档误导 |
| 5 | 拆分 `action_controller.py` | 2h | 可维护性 |
| 6 | 补 controller_worker 测试 | 2h | 覆盖率/稳定性 |
| 7 | 下沉 worker 通用逻辑 | 1.5h | UI/Core 分层更清晰 |
