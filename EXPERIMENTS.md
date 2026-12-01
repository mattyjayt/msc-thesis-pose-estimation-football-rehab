# Experiment and Environment Guide

This is the operational guide for **Rehab Motion v2**. The source of truth is Git; raw data and large artifacts remain outside Git.

## 1. Accounts and credentials

No API keys or hosted-service credentials are required for the local stack:

- **MLflow** will use a local file backend under `REHAB_ARTIFACT_ROOT/mlruns`; no MLflow account or tracking server is needed.
- **Streamlit** runs as a local Python web application; no Streamlit Cloud account is needed.
- **GitHub** authentication is needed to push from the Mac and pull on Brev.
- **Brev** needs an L4 CUDA instance and working SSH access.

Never commit credentials, tokens, `.env` files, or private keys.

## 2. One-time setup

### Mac M1

```bash
git clone <repository-url>
cd msc-thesis-pose-estimation-football-rehab
git switch v2
./scripts/setup.sh
```

`setup.sh` installs the pinned uv version if uv is absent, verifies its version, installs the locked Python 3.11 environment, runs tests, reports the real accelerator, and creates local workspace directories.

### Brev L4

Create an Ubuntu CUDA instance with approximately 100 GB storage, then:

```bash
ssh <brev-host>
sudo apt-get update
sudo apt-get install -y ffmpeg unar
git clone <repository-url>
cd msc-thesis-pose-estimation-football-rehab
git switch v2
./scripts/setup.sh --device cuda
source .venv/bin/activate
uv run rehab-motion doctor --device cuda
```

On Linux, setup adds the pip-installed cuDNN directory to `LD_LIBRARY_PATH` during venv activation. Activate the venv in every new Brev shell before temporal training; otherwise cuDNN convolutions can fail with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` even though the library file exists. Without activation, use the explicit fallback:

```bash
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

The setup script does not install NVIDIA drivers or CUDA itself; use Brev's CUDA image. `rehab-motion doctor --device cuda` must report `"selected_device": "cuda"` before training or batch inference.

## 3. Portable paths

Defaults are repository-local and Git-ignored:

| Variable | Default | Contents |
|---|---|---|
| `REHAB_DATA_ROOT` | `./data` | Raw videos and dataset manifests |
| `REHAB_ARTIFACT_ROOT` | `./artifacts` | Metrics, predictions, plots, selected overlays |
| `REHAB_CACHE_ROOT` | `./.cache` | Model and inference caches |

Override these per machine when using larger disks. Do not encode machine-specific paths in YAML.

## 4. Daily Git workflow

### On the Mac

```bash
git switch v2
git pull origin v2
git switch -c feature/v2-<feature>
# Edit, test, and run small experiments.
uv run pytest -q
uv run ruff check src tests app
git add <files>
git commit -m "<conventional commit>"
git push -u origin HEAD
```

Open a PR from `feature/v2-<feature>` into `v2`. (Git cannot represent `v2` and `v2/<feature>` simultaneously.) Push tested work even when the experimental result is negative. `main` remains the preserved v1 reference.

### On Brev

After the feature is reviewed and merged:

```bash
git switch v2
git pull origin v2
uv sync --extra dev --locked
uv run rehab-motion doctor --device cuda
```

Record `git rev-parse HEAD` in each run manifest. Do not normally commit or push from Brev.

## 5. Command order

### Available now: verified foundation

```bash
./scripts/setup.sh
uv run rehab-motion doctor                 # auto: MPS on this Mac when available
uv run rehab-motion doctor --device cpu   # explicit CPU smoke run
uv run rehab-motion init
uv run streamlit run app/Home.py
```

### Dataset acquisition

```bash
# Small real dataset on the Mac (correct/incorrect Vicon joint-angle movements)
uv run rehab-motion data download --dataset ui-prmd --profile reduced
uv run rehab-motion data validate --manifest data/ui_prmd/reduced/manifest.json
uv run rehab-motion data index --dataset ui-prmd

# UCF101: sample locally, full relevant subset on Brev
uv run rehab-motion data download --dataset ucf101 --profile sample
uv run rehab-motion data download --dataset ucf101 --profile full
uv run rehab-motion data validate --manifest data/ucf101/<profile>/manifest.json
```

Both UCF101 profiles download the official 6.48 GiB RAR once into the cache. The sample extracts exactly 100 clips: one clip from every source group for each of the four exercises. Full extracts all clips from those four classes. A RAR extractor (`unar`, `unrar`, `7z`, or `bsdtar`) is required before starting.

### UI-PRMD canonical artifacts

`data index` reads the Windows-1252 source description, maps each reduced repetition to its subject and original repetition, and exports both correct (`eXX_rN.txt`) and incorrect (`eXX_rN_inc.txt`) variants. It preserves the 117 Vicon angle channels in source order and reconstructs time at the documented 100 Hz without resampling. Anatomical names are intentionally not guessed.

Expected Git-ignored outputs under `data/ui_prmd/reduced/derived/`:

- `sequence_index.parquet` and `sequence_index.csv`: 1,326 rows with stable sequence, subject, exercise, repetition, label, timing, and portable path metadata.
- `sequences/<exercise>/<label>/*.npz`: compressed `float32` angle matrices and `float64` native time axes.
- `validation.json`: counts by subject/exercise/label and frame statistics.
- `schema.json`: array and feature-order contract.
- `overview.png`: subject imbalance, exercise counts, and native sequence-length distribution.

The verified reduced export has 663 correct and 663 incorrect sequences, 290,288 frames, and unequal retained counts across subjects. These are Vicon angles, not MediaPipe landmarks, and the initial label is binary execution correctness.

### Subject splits and training-only preprocessing

```bash
uv run rehab-motion data split --config configs/baseline_ui_prmd.yaml
uv run rehab-motion data preprocess --config configs/baseline_ui_prmd.yaml
```

The reviewed local split contains:

| Partition | Subjects | Sequences | Frames |
|---|---|---:|---:|
| Train | s01–s06 | 932 | 208,134 |
| Validation | s07–s08 | 206 | 41,327 |
| Test | s09–s10 | 188 | 40,827 |

Every partition contains equal correct/incorrect sequence counts. Split artifacts are under `derived/splits/subject_holdout_v1/` (Parquet/CSV index, manifest, overview PNG). Standardized artifacts are under `derived/preprocessed/standard/` (1,326 NPZ files, index, `scaler.json`, validation JSON). The scaler uses 208,134 training frames only; native timing and variable lengths are unchanged. Four training channels are constant and therefore retain zero variance; their scaler divisor is safely one.

### Feature baselines and evaluation

```bash
uv run rehab-motion features build --config configs/baseline_ui_prmd.yaml
uv run rehab-motion train --config configs/baseline_ui_prmd.yaml --model all
uv run rehab-motion evaluate --run-dir <printed-artifact-run-directory>
```

Each vector contains 12 statistics per Vicon channel (level, distribution, endpoints, deltas, and native-time slope), duration, and a ten-exercise one-hot encoding: 1,415 finite features per sequence. Logistic regression uses a second scaler fitted on training feature rows only. The threshold is fixed at 0.5; test data are not used for fitting or tuning. `evaluate` rebuilds reports from saved CSV predictions.

Verified local reference run: `artifacts/baseline-ui-prmd-20261130T154011Z`.

| Model | Validation balanced accuracy | Test balanced accuracy | Test macro-F1 | Test AUROC |
|---|---:|---:|---:|---:|
| Majority prior | 0.500 | 0.500 | 0.333 | 0.500 |
| Logistic regression | 0.796 | **0.936** | **0.936** | **0.984** |

The logistic model reaches 100% training accuracy, so overfitting remains visible. Test subjects s09/s10 score 0.933/0.947 balanced accuracy, but e03 (inline lunge) reaches only 0.556 despite 0.914 AUROC; 8 of its 18 test sequences appear in the 12-row failure file. This is one fixed holdout, not evidence of clinical readiness or robust cross-subject superiority.

Run artifacts include `metrics.json`, per-model split predictions, ranked test failures, per-subject/per-exercise metrics, confusion matrices, a comparison plot, and serialized models.

### Conv1D-GRU and TCN

```bash
uv run rehab-motion train --config configs/temporal_ui_prmd.yaml --model temporal-all
# Individually: --model gru or --model tcn
```

Both models receive 117 scaled Vicon channels plus the ten-exercise one-hot vector at each frame. GRU uses packed sequences; TCN masks padding before/between/after convolutions and uses masked mean/max pooling. Training uses AdamW, gradient clipping, and validation-loss early stopping with patience five. Test data are not used for model selection or threshold tuning.

Verified local reference run: `artifacts/temporal-ui-prmd-20261201T200830Z` (Mac MPS).

| Model | Parameters | Best epoch | Validation balanced accuracy | Test balanced accuracy | Test AUROC |
|---|---:|---:|---:|---:|---:|
| Logistic reference | — | — | 0.796 | **0.936** | **0.984** |
| Conv1D-GRU | 65,729 | 1 | 0.641 | 0.649 | 0.661 |
| TCN | 119,233 | 2 | **0.869** | 0.824 | 0.930 |

Both neural models underperform logistic regression on this fixed test holdout. GRU validation loss worsens immediately; TCN stops improving after epoch 2. The TCN e03 result (AUROC 1.000 but balanced accuracy 0.500) demonstrates why ranking and fixed-threshold metrics must both be reported. This negative result is retained without test-set tuning.

Temporal artifacts additionally include CPU-portable `.pt` checkpoints, epoch histories, and training plots. Saved checkpoints were independently reloaded on CPU and reproduced every test probability within floating-point tolerance.

### Pipeline interfaces still to be added

1. `rehab-motion pose extract --config <config.yaml>`
2. `rehab-motion overlays export --run-dir <artifact-run-dir> --clip <clip-id>`

One Python implementation supports both sample and full profiles; there is no duplicated download logic in separate shell scripts. Any shell wrapper only forwards arguments to the CLI.

## 6. Accelerator policy

| Workload | Mac M1 | Brev L4 |
|---|---|---|
| Unit tests, config validation | CPU | CPU |
| UI-PRMD temporal baselines | `auto`/MPS, CPU if unsupported | Optional CUDA |
| 100-clip UCF101 smoke pipeline | `auto`/MPS where supported | Optional CUDA |
| Full 499-clip pose inference | Not the default | CUDA |
| Full model comparisons | Small runs only | CUDA |

Always inspect `rehab-motion doctor`; never infer device availability from the hardware name alone. OpenCV video I/O remains CPU-bound even when model inference uses a GPU.

## 7. Artifact contract

Each run uses a directory such as:

```text
artifacts/baseline-ui-prmd-20261129T160000Z/
├── run.json                 # config, seed, status, dataset and evaluation contract
├── metrics.json             # overall metrics by model and split
├── per_group_metrics.csv    # subject- and exercise-level results
├── predictions/
│   └── <model>_<split>.csv  # row-level predictions with subject/sequence identifiers
├── plots/
│   ├── model_comparison.png
│   └── <model>_test_confusion_matrix.png
└── videos/
    ├── raw.mp4              # optional selected source clip
    └── overlay.mp4          # optional selected rendered comparison
```

Small manifests, metrics, and figures may be committed selectively under `results/v2/` after review. Raw data, full landmark tables, checkpoints, and video collections stay outside Git.

### Artifact transfer from Brev

Use `rsync` or `scp` to copy selected run directories back to the Mac:

```bash
rsync -av --progress <brev-host>:<remote-artifact-run-dir>/ ./artifacts/
```

Do not copy an entire raw dataset through Git or Streamlit.

## 8. Streamlit storage and video overlays

Streamlit has **no special `/data` directory**. When launched normally on the Mac, it is a local Python process and can read files allowed by the Mac's filesystem permissions. The app reads only from `REHAB_ARTIFACT_ROOT` and passes local MP4 paths to `st.video`; Streamlit serves the selected media to the browser over its local HTTP/WebSocket server.

The initial v2 policy is:

- Store raw source videos in the data root.
- Store pose landmarks and timestamps as structured data, not only burned pixels.
- Do **not** render an overlay MP4 for every video by default.
- Render a small number of representative success/failure clips to H.264 MP4 for reliable side-by-side playback.
- Reserve dynamic keypoint-over-video rendering for a later interactive inspector; synchronized client-side rendering adds complexity and is not required for the first evaluation suite.
- Cache any on-demand rendering and keep generated videos in the run's `videos/` directory.

The app uses `st.columns(2)` and `st.video(...)` for raw/overlay comparison. This does not stream raw data through GitHub or an external service.

If Docker is introduced later, the container cannot automatically see the Mac filesystem. Explicit read-only bind mounts will be required, for example `-v "$REHAB_ARTIFACT_ROOT:/artifacts:ro"` with `REHAB_ARTIFACT_ROOT=/artifacts`. Docker is not part of the current local setup.

## 9. Validation and interpretation gates

Before reporting a model comparison:

- Clip/source-group or subject separation is verified.
- Preprocessing is fitted on training data only.
- Native timestamps and sampling rates are preserved.
- Aggregate and per-subject/exercise metrics are available.
- Failure cases and uncertainty are reviewed.
- DTW-derived UCF101 targets are described as proxy movement similarity, never clinical quality.

Notebooks are for EDA and communication only. Acquisition, preprocessing, training, and evaluation must run through the package and CLI.
