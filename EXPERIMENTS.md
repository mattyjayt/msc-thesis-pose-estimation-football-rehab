# Experiment and Environment Guide

This is the operational guide for **Rehab Motion v3**. The source of truth is Git; raw data and large artifacts remain outside Git.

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
git switch v3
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
git switch v3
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

Every feature follows this mandatory order:

1. **Mac implementation and local review:** use the deterministic sample where applicable; run tests/lint and provide Jaime with commands, changed files, expected artifacts, metrics, and visual checks. Do not commit or push yet.
2. **Approval and publication:** after explicit local approval, commit and push the feature branch.
3. **Brev full-scale review:** Jaime pulls the reviewed commit, activates the venv, runs full-data processing/training on CUDA, and inspects the resulting artifacts.
4. **PR:** only after explicit Brev approval, open `feature/v3-<feature>` → `v3` and wait for CI.
5. **Final discussion and merge:** update documentation if needed, merge after Jaime's approval, and retain the feature branch until final project cleanup.

### On the Mac

```bash
git switch v3
git pull origin v3
git switch -c feature/v3-<feature>
# Edit, test, and run sample experiments; stop for local review.
uv run pytest -q
uv run ruff check src tests app
# After local approval only:
git add <files>
git commit -m "<conventional commit>"
git push -u origin HEAD
```

### On Brev

After the locally approved feature is pushed:

```bash
git fetch origin
git switch feature/v3-<feature>
git pull --ff-only
source .venv/bin/activate
uv sync --extra dev --locked
uv run rehab-motion doctor --device cuda
# Run the documented full-data verification; stop for Brev review.
```

Record `git rev-parse HEAD` in each run manifest. Do not normally commit or push from Brev. Push tested work even when the experimental result is negative. `main` remains v1 and `v2` remains the preserved classification/foundation line.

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

### Auxiliary UI-PRMD feature baselines and evaluation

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

### Auxiliary UI-PRMD Conv1D-GRU and TCN classifiers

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

### MediaPipe video pose (implemented; awaiting local review)

The locked adapter uses MediaPipe 0.10.35 Tasks PoseLandmarker lite float16 v1 in synchronous VIDEO mode with one pose and CPU inference. The official model bundle is cached by URL and SHA-256. Normalized/world landmarks, visibility, native-FPS timestamps, detection masks, source metadata, and failures are saved without interpolation. Sample selection is round-robin across exercises, not an alphabetical prefix.

```bash
# Mac: five deterministic clips, one per exercise plus a second BenchPress clip
uv run rehab-motion pose extract --config configs/pose_ucf101_sample.yaml

# Brev: all 499 selected clips (after local approval and push)
source .venv/bin/activate
uv run rehab-motion pose extract --config configs/pose_ucf101_full.yaml

# Export only selected overlays from saved arrays; no second inference pass
uv run rehab-motion overlays export --run-dir <pose-output-dir> --clip <clip-id>
```

Local reference output: `data/ucf101/sample/derived/pose/mediapipe-0.10.35-lite-c0.50/`. Rerunning resumes matching source hashes/extractor IDs. The five sequences, reports, contact sheet, and two overlays total approximately 2.4 MB; the cached model is 5.5 MB.

| Clip | Frames | Detection rate | Interpretation |
|---|---:|---:|---|
| BodyWeightSquats g01 | 267 | 1.000 | Full pose coverage |
| BenchPress g01 | 151 | 0.298 | Low coverage |
| BenchPress g02 | 81 | 0.605 | Low coverage |
| Lunges g01 | 262 | 0.008 | Almost entirely missing |
| PullUps g01 | 167 | 0.000 | No detected pose |

Overall: 928 decoded frames, 363 detected, no processing failures, one no-detection clip, and three low-detection clips. These are perception-quality findings, not movement-quality scores. No clips are silently excluded. The full dataset is required before judging exercise-level reliability.

This is a repair and clean implementation of the original research pipeline, not a replacement research question. Weak detection on particular exercises is a valid experimental result and is consistent with investigating how far pose-based similarity can go. Record plausible factors such as lighting, camera angle, body orientation, occlusion, equipment, and multiple people without claiming causation from a handful of clips. Lower MediaPipe confidence thresholds or alternate pose estimators are later controlled experiments: report their coverage and failure trade-offs, use identical clips/splits, and never select settings because they make held-out results look better. Multi-view capture, better lighting, explicit person selection/tracking, and 3D data remain future-work directions.

Brev L4 full verification (`feature/v3-video-pose`, commit `abe6b63`) processed all 499 clips: 76,020 frames, 67,397 detected frames (88.66%), zero processing failures, eight no-detection clips, 93 low-detection clips, and 65 MB of derived data. An immediate rerun processed zero clips, resumed 499, and reproduced identical totals.

| Exercise | Clips | Mean clip detection rate | Median |
|---|---:|---:|---:|
| BenchPress | 160 | 0.687600 | 0.803577 |
| BodyWeightSquats | 112 | 0.998767 | 1.000000 |
| Lunges | 127 | 0.947058 | 1.000000 |
| PullUps | 100 | 0.911410 | 1.000000 |

Seven of eight no-detection clips are BenchPress; the other is PullUps. Full-set Lunges and PullUps coverage is substantially better than their single local smoke clips, demonstrating why the five-clip profile is only a functionality check. BenchPress remains the clear perception weakness for follow-up analysis. MediaPipe used its configured CPU delegate; the L4 environment and EGL initialization do not imply GPU inference.

### V3.3 — Kinematics, pairs, and transparent DTW

`feature/v3-kinematics-dtw` converts normalized landmarks to aspect-corrected 2D pixel coordinates and computes left/right shoulder, elbow, hip, knee, and ankle angles. Angular velocity uses forward differences between consecutive valid observations and native timestamps. Visibility below 0.50 invalidates only dependent angles; no interpolation or resampling occurs.

The first real export showed that requiring all ten angles in one frame was too strict (20/928 frames). The tested contract now uses per-angle validity: each channel is standardized from valid **training-group observations only**, and a DTW cell cost is the root-mean-square difference over channels valid in both matched frames. Frames require at least one valid angle. This preserves partial observations without imputation; coverage and exclusions remain explicit.

Mac smoke export: 5 clips, 928 frames, 363 valid-angle frames, 256 KB, with 0 processed/5 resumed on rerun. An independent audit passed every array shape, native time axis, angle-validity mask, 0–180 degree range, missing-detection rule, and angular-velocity value. The five clips occupy training groups only, so they are not used for a misleading local validation/test score. The synthetic contract run in `artifacts/dtw-contract-synthetic/` is explicitly a software test, not research performance.

These results concern single-view videos recorded from particular camera angles under uncontrolled lighting, framing, occlusion, equipment, and background conditions. Left/right landmark asymmetry and 2D projection can lose movement information. A calibrated, well-lit multi-camera setup would be a materially different acquisition problem and could support different pose/3D conclusions; this pipeline must not transfer its performance claims to that setting without a separate experiment.

Full source-group split: g01–g15 train, g16–g20 validation, g21–g25 test. Unique unordered pairs are constructed only within exercise and split. Same-group versus different-group AUROC is a sanity check on distance behavior, not clinical ground truth. The classification threshold is selected on validation pairs only. DTW uses a 0.20 Sakoe–Chiba window, path-length-normalized distance, and `similarity = exp(-distance)`. Pairs below 0.50 valid-angle coverage or 20 valid frames remain in prediction files as `insufficient_quality`. Pairs whose valid channels cannot form a shared-angle DTW path remain as `no_shared_dtw_path` with NaN scores and a shared-channel count; they do not abort the run or receive invented distances.

```bash
uv run rehab-motion kinematics export --config configs/similarity_ucf101_full.yaml
uv run rehab-motion similarity dtw --config configs/similarity_ucf101_full.yaml
```

Expected full artifacts: kinematics arrays/index/overview; source split index; training-only scaler; all pair predictions including exclusions; aggregate/per-exercise metrics; configuration; and DTW overview. Numba compiles the tested DTW recurrence for full-pair workloads. No learned similarity model is trained in this feature.

### Primary v3 video-similarity roadmap

The first implementation feature is `feature/v3-video-pose`, created only after the realigned `v3` documentation is published. Work proceeds through the standard local-approval → push → Brev-approval → PR gates.

1. **MediaPipe adapter:** decode each selected UCF101 clip; persist landmarks, visibility, native timestamps, source metadata, configuration, and processing status. Run the deterministic 100-clip sample on Mac and all 499 relevant clips on Brev.
2. **Pose-quality gate:** report failed/missing/low-visibility frames and inspect representative skeleton overlays. Define inclusion and warning rules before training; do not silently hide bad detections.
3. **Kinematic features:** derive translation/scale-normalized joint angles, limb orientations, useful temporal derivatives, and visibility masks without arbitrary resampling.
4. **Leakage-safe pairs:** split UCF101 source groups/videos before creating same-exercise reference/comparison pairs. A source video belongs to exactly one partition; self-pairs are sanity checks, not training samples.
5. **Transparent DTW target:** calculate pairwise multivariate DTW on processed kinematics. Fit distance-to-similarity scaling on training pairs only. DTW defines the engineering target, not clinical truth.
6. **Simple baselines:** mean prediction, direct DTW, and regularized regression on engineered pair features.
7. **Temporal similarity models:** reuse GRU/TCN as shared-weight encoders with a symmetric head, so `score(A,B) == score(B,A)`. Start with fixed configurations; no test-driven tuning.
8. **Held-out evaluation:** report MAE, RMSE, Spearman correlation, calibration, runtime, and failures by exercise, sequence-length difference, and pose quality. Compare learned approximation with direct DTW rather than assuming a neural model is better.
9. **Auxiliary UI-PRMD analysis:** retain existing correctness results and optionally compare within/between execution-label pair similarities. This is controlled supporting evidence, not rehabilitation-outcome validation.
10. **Two-video Streamlit:** reference/comparison inputs, same-exercise validation, pose previews, quality warnings, similarity score, timeline differences, and explicit expert-review limitations.
11. **Final verification and thesis writing:** reproduce sample/full runs, preserve negative results, document configurations and limitations, and state that UCF101 has no genuine before/after rehabilitation pairs.

The initial `pose extract` and `overlays export` interfaces are implemented. Later roadmap commands remain to be built through the same review gates. One Python implementation supports sample and full profiles; no separate Mac/Brev processing logic. Any shell wrapper only forwards arguments to the CLI.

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

Small manifests, metrics, and figures may be committed selectively under `results/v3/` after review. Raw data, full landmark tables, checkpoints, and video collections stay outside Git.

### Artifact transfer from Brev

Use `rsync` or `scp` to copy selected run directories back to the Mac:

```bash
rsync -av --progress <brev-host>:<remote-artifact-run-dir>/ ./artifacts/
```

Do not copy an entire raw dataset through Git or Streamlit.

## 8. Streamlit storage and video overlays

Streamlit has **no special `/data` directory**. When launched normally on the Mac, it is a local Python process and can read files allowed by the Mac's filesystem permissions. The app reads only from `REHAB_ARTIFACT_ROOT` and passes local MP4 paths to `st.video`; Streamlit serves the selected media to the browser over its local HTTP/WebSocket server.

The initial v3 policy is:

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
