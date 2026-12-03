# Reproduction Guide

Run commands from the repository root. The same Python package and configurations support local development and accelerated full-data experiments.

## Requirements

- Python 3.11 and uv, installed by the setup script where permitted
- Git and FFmpeg
- A RAR extractor (`unar`, `unrar`, `7z`, or `bsdtar`) for UCF101 acquisition
- Sufficient disk space for the approximately 6.48 GiB UCF101 archive and extracted data

Generated datasets, arrays, checkpoints, caches, overlays, and run artifacts remain outside Git.

## Setup

```bash
./scripts/setup.sh
uv run rehab-motion doctor
uv run pytest -q
uv run ruff check src tests app
```

The doctor reports paths, video tools, disk space, PyTorch, and MediaPipe. No API key, MLflow server, Streamlit account, or hosted tracking service is required.

## Compute environments and cleanup

Every acquisition, processing, training, evaluation, and application stage can run locally given sufficient compute and storage. CPU execution is supported but slower; compatible Mac MPS and CUDA environments can accelerate supported training operations. No hosted service is required.

Brev was simply a more capable Ubuntu/CUDA development environment used to verify the full-data experiments. It is not a deployment or reproduction dependency, and the instance used for this project is stopped. If you use a temporary cloud machine, copy the required run artifacts back to your local data directory and stop that machine through its provider when finished.

The setup script creates a local `.venv`; generated datasets, models, plots, converted videos, and caches remain in Git-ignored project directories. Stop Streamlit with `Ctrl+C`. Repeated pipeline commands resume valid existing outputs, so remove a generated run directory only when you intentionally want to regenerate it.

## UCF101 acquisition

```bash
# Deterministic 100-clip sample
uv run rehab-motion data download --dataset ucf101 --profile sample
uv run rehab-motion data validate --manifest data/ucf101/sample/manifest.json

# Full 499-clip relevant subset
uv run rehab-motion data download --dataset ucf101 --profile full
uv run rehab-motion data validate --manifest data/ucf101/full/manifest.json
```

Acquisition and processing are resumable. A completed invocation may report zero newly processed clips because existing valid outputs were resumed.

## Primary similarity pipeline

Run the stages in order.

```bash
# Pose: use the sample configuration for a local smoke run
uv run rehab-motion pose extract --config configs/pose_ucf101_sample.yaml

# Full pose, kinematics, DTW, and learned models
uv run rehab-motion pose extract --config configs/pose_ucf101_full.yaml
uv run rehab-motion kinematics export --config configs/similarity_ucf101_full.yaml
uv run rehab-motion similarity dtw --config configs/similarity_ucf101_full.yaml
uv run rehab-motion similarity train --config configs/similarity_models_ucf101_full.yaml
```

Full learned-model training benefits from an appropriate accelerator. The Streamlit application only consumes completed artifacts and does not require full retraining.

## Full artifact location

```text
data/ucf101/full/derived/kinematics/
└── mediapipe-0.10.35-lite-c0.50-angles2d-v1-v0.50/
    ├── arrays/
    ├── dtw/
    ├── learned/window-0.20-seed-42/
    │   ├── models/
    │   ├── predictions/
    │   ├── metrics.json
    │   ├── failure_strata.csv
    │   └── plots/
    ├── configuration.json
    ├── manifest.json
    └── scaling/scaler.json
```

Prediction files retain computed and excluded pairs. Synthetic contract outputs are software tests only and must not replace the real full-run artifacts.

## Streamlit application

Required local inputs:

1. Held-out UCF101 videos for groups 21–25. The full download supplies these automatically; a custom sample manifest is also supported when it contains held-out groups.
2. The full learned-run predictions and metrics at the path above.
3. FFmpeg on PATH for cached browser-compatible playback.

```bash
uv run streamlit run app/Home.py
```

The app uses frozen real predictions and reports missing artifacts rather than generating substitute scores. Shared controls play, pause, and scrub both videos on native recording time; optional pose overlays and 2D skeletons reuse saved local landmarks. Native-time angle plots remain separate from DTW-aligned angle differences. Playback conversion, overlays, and angle inspection use Git-ignored local caches. Source videos are not modified.

The selected recordings are held-out same-exercise examples, not verified before/after-injury or same-athlete pairs.

## Auxiliary UI-PRMD pipeline

```bash
uv run rehab-motion data download --dataset ui-prmd --profile reduced
uv run rehab-motion data validate --manifest data/ui_prmd/reduced/manifest.json
uv run rehab-motion data index --dataset ui-prmd
uv run rehab-motion data split --config configs/baseline_ui_prmd.yaml
uv run rehab-motion data preprocess --config configs/baseline_ui_prmd.yaml
uv run rehab-motion features build --config configs/baseline_ui_prmd.yaml
uv run rehab-motion train --config configs/baseline_ui_prmd.yaml --model all
uv run rehab-motion train --config configs/temporal_ui_prmd.yaml --model temporal-all
```

These commands concern correct/incorrect classification, not the primary two-video similarity task.

## Runtime notes

On CUDA systems, ensure the environment’s cuDNN libraries are visible to PyTorch. On Mac, supported operations may use MPS while verification remains available on CPU. Repeated commands intentionally resume valid artifacts; do not mix outputs from different extractor/configuration roots.
