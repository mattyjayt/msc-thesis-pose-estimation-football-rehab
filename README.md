# Rehab Motion v2

Reproducible movement assessment from pose-derived time series, rebuilt from an MSc Data Analytics thesis on football rehabilitation exercises.

> **Status:** v2 foundation in progress. The original notebooks and reported v1 results are preserved for reference, not treated as validated clinical evidence.

## What v2 changes

- Separates EDA notebooks from executable data, feature, training, and evaluation pipelines.
- Replaces random overlapping-window splits with clip/group- or subject-independent evaluation.
- Fits preprocessing on training data only and preserves native temporal metadata.
- Starts with UI-PRMD and the four original UCF101 exercise classes; UI-PRMD now has tested canonical sequences, subject-disjoint splits, training-only standardization, and reproducible majority/logistic baselines.
- Establishes corrected feature, DTW, Conv1D-GRU, and TCN baselines before considering transformers.
- Compares pose estimators through a common adapter rather than coupling the repository to one vendor.
- Produces reproducible metrics, predictions, plots, failure cases, and selected video overlays.
- Runs the same code on a Mac M1 and an on-demand Brev L4 CUDA instance without Google Drive or Colab.

The initial scope is explicitly **2D pose + temporal models**. 3D lifting, VLMs, football-specific expansion, and additional exercises are parked.

## Quick start

Requirements: Git, FFmpeg, a RAR extractor for UCF101 (`unar`, `unrar`, `7z`, or `bsdtar`), and permission to install the pinned uv/Python versions. `scripts/setup.sh` installs uv when absent and creates the locked Python 3.11 environment.

```bash
git switch v2
./scripts/setup.sh
uv run streamlit run app/Home.py
```

Useful checks:

```bash
uv run rehab-motion doctor
uv run pytest -q
uv run ruff check src tests app
```

No MLflow account, Streamlit account, API key, or cloud tracking server is required.

## Repository layout

```text
app/                 Local Streamlit artifact browser
configs/             Typed experiment configurations
src/rehab_motion/    Reusable package and CLI
scripts/             Thin environment and pipeline wrappers
tests/               Unit and data-integrity tests
notebooks/           Legacy v1 notebooks; future EDA only
results/             Preserved v1 results; selected reviewed v2 summaries
data/                Local raw data (Git-ignored)
artifacts/           Local run outputs (Git-ignored)
```

See **[EXPERIMENTS.md](EXPERIMENTS.md)** for setup, Mac/Brev command order, Git flow, accelerators, artifact contracts, and video handling.

## Branching

- `main`: preserved thesis/v1 state.
- `v2`: integration branch for the rebuild.
- `feature/v2-<feature>`: focused implementation branches merged into `v2` by PR.

Push tested code regardless of whether its experimental result improves a metric. Negative results remain part of the evidence.

## Datasets and license boundaries

Raw datasets, model checkpoints, generated caches, and most run artifacts are not committed. Dataset-specific licenses remain with their respective owners. Download manifests record source URLs and SHA-256 checksums. The verified UI-PRMD reduced download contains 1,326 movement files (663 correct and 663 incorrect), represented by Vicon joint-angle sequences; its initial target is binary execution correctness, split by subject. UCF101 remains a proxy-target dataset, with clips kept separate by source group.

## Important research limitation

The original UCF101 pipeline generates DTW-derived proxy targets, not clinical annotations. v2 will not present these outputs as fatigue, pain, rehabilitation progress, clinical correctness, or return-to-play readiness.
