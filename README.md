# Measuring Movement, Not Just Motion

### A Pose-Based DTW + LSTM Pipeline for Football Rehab — Refined & Extended

**Author:** Jaime Tellie

**Thesis:** MSc Data Analytics – August 2025

---

## 📖 Overview

This repository contains the implementation of my MSc Data Analytics thesis and its refined, extended research pipeline:

> *“Measuring Movement, Not Just Motion: A Pose-Based, DTW+LSTM Pipeline for Football Rehab.”*

The project investigates **movement quality and similarity from single-view videos**. The original study used pose landmarks, engineered movement features, windowed Dynamic Time Warping (DTW), and temporal regression models. The refined implementation extends this direction with reproducible MediaPipe processing, confidence-aware joint angles, whole-video DTW similarity, PyTorch GRU/TCN models, and an interactive two-video Streamlit explorer.

📄 **Read the full thesis:**

[SDC_MSc_Data_Analytics_IV_Project_Thesis___Jaime_Tellie.pdf](./SDC_MSc_Data_Analytics_IV_Project_Thesis___Jaime_Tellie.pdf)

The original notebooks, results, and figures remain preserved alongside the refined implementation. The exact pre-refinement repository is archived under the `archive/original-v1` tag.

---

## 🏗️ Pipeline Architecture

1. **Video Acquisition & Preprocessing**
   - Four UCF101 exercises with deterministic data manifests
   - Native video timing and variable sequence lengths retained
   - Pose-quality and processing failures reported explicitly

2. **Pose Estimation & Angle Extraction**
   - MediaPipe Pose Landmarker in VIDEO mode
   - Shoulder, elbow, hip, knee, and ankle joint angles
   - Angular velocity derived from consecutive valid observations

3. **Confidence-Aware Representation**
   - Per-angle validity masks for missing or low-visibility landmarks
   - No interpolation or arbitrary temporal resampling
   - Training-only feature standardization

4. **Movement Similarity with DTW**
   - Same-exercise reference and comparison videos
   - DTW aligns movement phases despite differences in tempo
   - Normalized distance converted to a bounded similarity score

5. **Temporal Similarity Models**
   - Shared-weight GRU and TCN encoders read both videos
   - A symmetric comparison head ensures pair order does not change the score
   - Mean and ridge baselines provide simpler comparisons

6. **Evaluation & Visual Review**
   - Held-out error, ranking, calibration, runtime, and failure analysis
   - Source groups separated before pair construction
   - Streamlit synchronized original/overlay playback, 2D skeletons, quality evidence, and native-time/DTW-aligned angle plots

---

## 📊 Results

### Original thesis findings

- **Basic angle features** outperformed the expanded feature set in **3/4 exercises**.
- Squat: **R² = 0.703, MAE = 0.085**.
- Lunges: **R² = 0.612, MAE = 0.067**.
- Bench Press: **R² = 0.560, MAE = 0.086**.
- Derived features improved only **Pull-Ups**: **R² = 0.657 vs. 0.612**.

These are historical window-level degradation-regression results from the original study.

### Refined implementation findings

The refined pipeline processed **499 UCF101 videos**. Models were evaluated on unseen source groups using **967 computed test pairs**, with **187 excluded candidates retained explicitly**.

| Model | MAE ↓ | RMSE ↓ | Spearman ↑ |
|---|---:|---:|---:|
| Mean | 0.1064 | 0.1457 | Undefined |
| Ridge | 0.0653 | 0.0897 | 0.7673 |
| GRU | 0.0627 | 0.0857 | 0.7853 |
| **TCN** | **0.0550** | **0.0708** | **0.8205** |

The shared TCN was the strongest aggregate approximation of whole-video DTW similarity. GRU performed better on PullUps, while larger duration mismatches reduced ranking quality.

👉 **Interpretation:** learned temporal models can approximate pose-derived movement similarity on unseen recordings. Original and refined metrics are not directly comparable because they predict different targets at different temporal scales.

---

## 🛠️ Tech Stack

- **Pose Estimation:** MediaPipe Tasks API
- **Video I/O:** OpenCV and FFmpeg
- **Data Handling:** NumPy, Pandas, PyArrow
- **Original Notebooks:** TensorFlow/Keras, Conv1D and GRU/LSTM experiments
- **Refined Models:** PyTorch GRU/TCN, scikit-learn baselines
- **DTW:** NumPy and Numba
- **Visualization:** Matplotlib, Plotly, Streamlit
- **Reproducibility:** Python 3.11, uv, YAML configurations, fixed seeds

---

## 📌 Key Contributions

- ⚽ **Football rehabilitation focus:** movement comparison designed to support future expert assessment
- 🧩 **Modular pipeline:** video → pose → kinematics → DTW → temporal similarity → visual review
- ⏱️ **Tempo-aware comparison:** DTW aligns complete movements performed at different speeds
- 🔎 **Confidence-aware analysis:** missing observations and quality exclusions remain visible
- 🧠 **Temporal modelling:** symmetric GRU/TCN encoders evaluated on unseen source groups
- 🖥️ **Interactive inspection:** side-by-side videos, similarity results, and joint-angle plots

---

## 🚀 Getting Started

```bash
./scripts/setup.sh
uv run rehab-motion doctor
uv run pytest -q
uv run streamlit run app/Home.py
```

The Streamlit explorer requires local held-out UCF101 videos from the full download and the verified full-run prediction artifacts. Data acquisition, processing commands, and artifact setup are documented in the [Reproduction Guide](docs/REPRODUCTION.md).

All pipeline stages can run locally given sufficient compute and storage. Brev provided a more capable Ubuntu/CUDA development environment for full-data experiments; it is optional and no cloud instance is left running.

---

## ⚠️ Research Scope

This is a research implementation for **movement-similarity analysis and expert review**. UCF101 does not contain verified longitudinal rehabilitation pairs or expert similarity labels. Scores must not be interpreted as diagnosis, technique correctness, recovery percentage, pain, fatigue, or return-to-play readiness.

---

## 🔮 Future Work

- Expert-labelled movement similarity and genuine longitudinal rehabilitation data
- Controlled shared-versus-exercise-specific model comparisons
- Temporal degradation playback for locating where two movements diverge during expert review
- Multi-view or 3D pose and standardized acquisition
- Larger, balanced datasets and football-specific actions
- Pose-estimator, viewpoint, occlusion, and acquisition-quality comparisons

---

## Documentation

- [Methodology & Findings](docs/RESEARCH.md)
- [Original versus Refined](docs/ORIGINAL_VS_EXTENDED.md)
- [Reproduction Guide](docs/REPRODUCTION.md)
