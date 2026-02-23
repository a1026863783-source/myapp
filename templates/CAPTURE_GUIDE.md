# Template Capture Quick Guide

## Goal

Collect required assets so recognition can run end-to-end:

- `templates/cards/*.png`
- `templates/buttons/*.png`
- `templates/anchors/game_logo.png`

## Fastest Workflow

1. Keep game window stable:
   - fixed UI scale
   - fixed resolution/aspect ratio
   - no UI theme switching while collecting
2. Run assistant to see next target:
   - `python3 scripts/template_capture_assistant.py --next`
3. Capture one clean screenshot in the matching game state.
4. Crop target region and save exactly to printed path.
5. Repeat until assistant reports `all_done`.
6. Verify:
   - `python3 check_templates.py`
   - `python3 scripts/project_self_check.py --strict`

7. (Optional) Calibrate region boxes interactively:
   - `python3 scripts/region_calibrator.py --image <screenshot_path>`
   - `python3 scripts/apply_region_calibration.py --regions templates/_calibration/regions.json`
   - 输出 `regions_norm` 使用左下角原点（`region_origin=bottom_left`）。

## Capture Rules

- Save as `PNG`.
- Name must match exactly (case-sensitive).
- Crop tightly around element, keep 1-2 px border.
- Avoid mouse hover highlight, animation frames, and motion blur.
- Prefer one single visual style for all templates (same skin/font).

## Ambiguity Tips

- `J.png` vs `joker_*`: for jokers, include the top half of the `O` in `JOKER` to reduce confusion with `J`.
- `joker_small.png` vs `joker_big.png`: shape is often similar; keep color information clear and avoid over-compressing.
- `btn_double.png` vs `btn_super_double.png`: both contain `加倍`, so include enough left-side context to preserve `超级`.
- 出牌区/三底牌可以使用缩小版：系统已支持多尺度匹配（出牌区普通牌默认约 `0.74~0.86`、出牌区大小王约 `0.52~0.64`、三底牌普通牌约 `0.46~0.60`、三底牌大小王约 `0.27~0.47`）。
- 按钮检测默认 `region_first`：先在 `buttons_region` 搜索，未命中会自动回退全窗口。
- 出牌区默认会对 `played_*_region` 做边距外扩（`played_region_margin`），应对多张连出占位变大。

## Required Files

Cards (`rank_only` mode):

- `3.png`
- `4.png`
- `5.png`
- `6.png`
- `7.png`
- `8.png`
- `9.png`
- `10.png`
- `J.png`
- `Q.png`
- `K.png`
- `A.png`
- `2.png`
- `joker_small.png`
- `joker_big.png`

Buttons (required):

- `btn_play.png`
- `btn_pass.png`
- `btn_yaobuqi.png`
- `btn_no_double.png`
- `btn_double.png`
- `btn_super_double.png`
- `btn_call_landlord.png`
- `btn_no_call.png`
- `btn_rob_landlord.png`
- `btn_no_rob.png`

Anchor (required):

- `templates/anchors/game_logo.png`

Optional:

- `templates/buttons/btn_game_over.png`
- `templates/buttons/btn_continue_game.png`
- `templates/buttons/btn_start_game.png`
- `提示/提醒`相关按钮不需要采集（当前策略不依赖）
