# Calibration Samples

This directory stores reference samples for manual/automatic scale calibration.

## Bottom Cards Samples

Source: `/mnt/c/Users/zhou/Desktop`

- `templates/_calibration/bottom_cards/dizhusandipai10.png`
  - maps to template: `templates/cards/10.png`
  - observed scale vs hand template (approx): `0.51`
- `templates/_calibration/bottom_cards/dizhusandipaiA.png`
  - maps to template: `templates/cards/A.png`
  - observed scale vs hand template (approx): `0.53`
- `templates/_calibration/bottom_cards/dizhusandipaixiaowang.png`
  - maps to template: `templates/cards/joker_small.png`
  - observed scale vs hand template (approx): `0.37`

## Current Config Bands

From `config.json`:

- `bottom_rank_scale_min/max`: `0.46 ~ 0.60`
- `bottom_joker_scale_min/max`: `0.27 ~ 0.47`

## Regions

- Initial region profile generated from screenshot:
  - `templates/_calibration/regions.json`
  - `regions_norm` uses bottom-left origin (`region_origin=bottom_left`)
- Recalibrate interactively:
  - `python3 scripts/region_calibrator.py --image /mnt/c/Users/zhou/Desktop/zhenggecahungkou.png`
- Apply recalibrated regions into config:
  - `python3 scripts/apply_region_calibration.py --regions templates/_calibration/regions.json`
