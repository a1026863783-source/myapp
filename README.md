# Dou Dizhu Automation (Current Workspace)

This workspace contains:

- Frontend automation pipeline (`main.py`, `core/*`, `utils/*`)
- PerfectDou backend bridge (`backend/perfectdou_server.py`, Python 3.7)
- AlphaDou bidding adapter (embedded in `backend/perfectdou_server.py`)

## Current Status

- Core modules are implemented: window manager, recognizer, state machine, AI interface, action controller.
- Backend decision service is implemented with calling/playing phases and fallback policy.
- Unit tests exist and can be run with `unittest`.
- Runtime artifacts and redundant sidecar scripts have been removed to keep the project lean.

## Quick Commands

Template check:

```bash
python3 check_templates.py
```

Template capture assistant:

```bash
python3 scripts/template_capture_assistant.py
```

Watch missing items while collecting:

```bash
python3 scripts/template_capture_assistant.py --watch
```

Project self-check (templates + unit tests):

```bash
python3 scripts/project_self_check.py
```

Run backend in WSL:

```bash
./scripts/run_perfectdou_backend_wsl.sh
```

Backend smoke check after server is up:

```bash
python3 scripts/project_self_check.py --skip-tests --smoke-base-url http://127.0.0.1:5000
```

## Card Engines

Card recognition can run in `template`, `knn`, or `cnn` mode:

- `recognition.card_engine`: `template` / `knn` / `cnn`
- `recognition.disable_recognition_validation`: when `true`, emit raw per-frame
  recognition directly (no cache/sticky/anti-flicker validation in full mode)

KNN mode:

- `recognition.knn_dataset_dir`: sample dataset path (default `dataset`)
- `recognition.knn_norm_size`: sample normalization size (default `32`)

CNN mode:

- Train model from folder dataset:
  `python3 scripts/train_cnn.py --dataset-dir dataset --output cnn_model.pth`
- `recognition.cnn_model_path`: trained checkpoint path (default `cnn_model.pth`)
- `recognition.cnn_norm_size`: input normalization size (default `32`)
- `recognition.cnn_min_confidence`: confidence gate for strict regions

Notes:

- `requirements.txt` includes template/KNN dependencies.
- CNN additionally needs `torch` and `torchvision`.
- All ML modes reuse contour extraction and keep template fallback for unstable regions.

## YOLO Workflow (Downloaded Dataset)

If you downloaded a YOLO dataset (for example `Poker-Detection.v10i.yolov8`), run:

```bash
python3 scripts/prepare_project_yolo_dataset.py --clean-output
```

Then train:

```bash
python3 scripts/train_project_yolo.py --data dataset_yolo_project/data.yaml --device cpu
```

Optional ONNX export:

```bash
python3 scripts/train_project_yolo.py --data dataset_yolo_project/data.yaml --device cpu --export-onnx
```

## Completion Definition

Project is considered complete when all items below are done:

- `templates/cards` / `templates/buttons` / `templates/anchors` required assets are fully collected.
- `python3 scripts/project_self_check.py --strict` passes.
- Backends pass smoke check:
  `python3 scripts/project_self_check.py --skip-tests --smoke-base-url http://127.0.0.1:5000 --strict`
- Real-game run on Windows frontend environment succeeds for a full game cycle:
  recognize -> decide -> operate -> verify.

## Remaining Manual Work

- Collect real game templates (cannot be auto-generated reliably).
- Run `main.py` on Windows Python environment with `pywin32` (clicks use Win32 window messages, no cursor move).
- Perform live calibration and threshold tuning if recognition confidence is low.
- Follow capture instructions in `templates/CAPTURE_GUIDE.md`.
