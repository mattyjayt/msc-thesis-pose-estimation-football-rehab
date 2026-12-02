# Rehab Motion v3

Reproducible **video-to-video movement-similarity assessment** from pose-derived time series, continuing an MSc Data Analytics thesis on football rehabilitation exercises.

> **Status:** V3.4–V3.6 are fully verified on Brev. On 967 unseen-source test pairs, the shared TCN approximates direct-DTW similarity with MAE 0.0550, RMSE 0.0708, and Spearman 0.8205, outperforming mean, ridge, and GRU baselines. All 187 exclusions remain visible. The two-video Streamlit held-out pair explorer is implemented and awaiting final local visual review. Next: consolidated documentation and the final Original/Extended comparison. Existing UI-PRMD classification experiments are auxiliary evidence, not the primary task.

## Primary question

Given a reference video and a comparison video of the same exercise, can pose-based temporal models estimate their movement similarity accurately and efficiently on completely unseen source videos?

The intended output is a transparent engineering score for expert review—for example, comparing an athlete's earlier and later movement. It is **not** a diagnosis, recovery percentage, clinical correctness judgement, or return-to-play recommendation.

## What v3 changes

- Restores two-video technique similarity as the primary task; v2 binary correctness models remain auxiliary baselines.
- Separates EDA notebooks from executable data, feature, training, and evaluation pipelines.
- Splits source videos/groups **before** creating pairs or windows; UI-PRMD remains subject-independent.
- Fits preprocessing and target scaling on training data only and preserves native temporal metadata.
- Builds MediaPipe pose and quality checks before corrected pairwise DTW and learned similarity models.
- Reuses Conv1D-GRU and TCN as shared-weight sequence encoders with symmetric similarity heads.
- Compares learned models against direct DTW and simple regression baselines using held-out pairs.
- Produces reproducible metrics, pair-level predictions, plots, failure cases, and selected video overlays.
- Runs the same code on Mac M1/MPS using a deterministic sample and Brev L4/CUDA using full datasets.

The initial scope remains **2D pose + temporal models**. 3D lifting, VLMs, football-specific expansion, additional exercises, and RTMPose are deferred unless measured MediaPipe limitations justify a comparison.

## Quick start

Requirements: Git, FFmpeg, a RAR extractor for UCF101 (`unar`, `unrar`, `7z`, or `bsdtar`), and permission to install the pinned uv/Python versions. `scripts/setup.sh` installs uv when absent and creates the locked Python 3.11 environment.

```bash
git switch v3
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

### Two-video held-out pair explorer

The app uses the actual full-run test prediction tables rather than recomputing or inventing scores. Install the Git-ignored Brev artifact archive at the repository root, then launch Streamlit:

```bash
tar -xzf v3-streamlit-artifacts.tar.gz
uv run streamlit run app/Home.py
```

The explorer lists locally available UCF101 source groups 21–25 from the sample manifest. It provides side-by-side H.264 playback, symmetric pair lookup, direct-DTW/TCN/GRU/ridge/mean predictions, quality and exclusion states, frozen aggregate and per-exercise metrics, and optional local MediaPipe angle plots. Videos, converted playback files, pose arrays, and model caches remain outside Git.

These clips demonstrate engineering similarity between exercise recordings—not before/after injury, verified athlete identity, clinical correctness, or recovery. Optional angle inspection preserves native timing and missing observations and requires no Brev instance.

Run the bounded five-clip MediaPipe smoke pipeline:

```bash
uv run rehab-motion pose extract --config configs/pose_ucf101_sample.yaml
uv run rehab-motion overlays export --run-dir <pose-output-dir> --clip <clip-id>
```

MediaPipe Tasks runs on CPU in this feature; subsequent PyTorch temporal models use MPS/CUDA. See `EXPERIMENTS.md` for the verified five-clip quality report and full 499-clip Brev results.

Convert saved poses into joint-angle movement series and run the full transparent DTW baseline:

```bash
uv run rehab-motion kinematics export --config configs/similarity_ucf101_sample.yaml
uv run rehab-motion kinematics export --config configs/similarity_ucf101_full.yaml
uv run rehab-motion similarity dtw --config configs/similarity_ucf101_full.yaml
```

The real DTW command intentionally requires the full source-group profile. The five-clip local set verifies kinematics and resume behavior; synthetic adversarial tests verify split/scaling/DTW contracts without presenting smoke pairs as held-out evidence.

After reviewing and pushing the learned-similarity feature, rerun DTW once to add per-pair runtime, then train the fixed mean/ridge/GRU/TCN comparison on Brev:

```bash
uv run rehab-motion similarity dtw --config configs/similarity_ucf101_full.yaml
uv run rehab-motion similarity train --config configs/similarity_models_ucf101_full.yaml
```

The learned models approximate direct-DTW similarity. Training uses computed train pairs only, checkpoints minimize validation MSE, and test is evaluated once per frozen model. Inputs contain standardized angles plus validity masks; the pair head is symmetric. Outputs include MAE, RMSE, bias, Spearman, calibration bins, per-pair runtime, exercise/quality/length failure strata, high-error cases, histories, and portable checkpoints. Direct DTW is the target reference, so its zero approximation error is expected—not an independent validation result.

## Repository layout

```text
app/                 Local Streamlit artifact browser; future two-video comparison
configs/             Typed experiment configurations
src/rehab_motion/    Reusable package and CLI
scripts/             Thin environment and pipeline wrappers
tests/               Unit and data-integrity tests
notebooks/           Legacy v1 notebooks; future EDA only
results/             Preserved v1 results; selected reviewed experiment summaries
data/                Local raw data (Git-ignored)
artifacts/           Local run outputs (Git-ignored)
```

See **[EXPERIMENTS.md](EXPERIMENTS.md)** for setup, Mac/Brev command order, Git flow, accelerators, artifact contracts, and video handling.

## Branching

- `main`: preserved thesis/v1 state.
- `v2`: preserved completed classification/foundation line.
- `v3`: active integration branch for video-to-video similarity.
- `feature/v3-<feature>`: focused implementation branches merged into `v3` by PR after local and Brev review.

Push tested code regardless of whether its experimental result improves a metric. Negative results remain part of the evidence.

## Datasets and license boundaries

Raw datasets, model checkpoints, generated caches, and most run artifacts are not committed. Dataset-specific licenses remain with their respective owners. Download manifests record source URLs and SHA-256 checksums.

UCF101 supplies four exercise classes for the main video-similarity pipeline: BenchPress, BodyWeightSquats, Lunges, and PullUps. It does not contain genuine paired before/after rehabilitation recordings or clinical assessments. UI-PRMD supplies 1,326 Vicon angle repetitions with correct/incorrect labels for auxiliary controlled-data experiments.

## Important research limitation

DTW-derived targets define mathematical movement similarity under a selected pose representation; they are not independent human or clinical judgements. A learned model can approximate that definition, but its added value must be demonstrated through held-out accuracy, robustness, and runtime comparisons rather than assumed. A physiotherapist remains responsible for interpretation and decisions.
