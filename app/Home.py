"""Explore verified held-out two-video similarity predictions."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from rehab_motion.demo import (
    available_test_clips,
    browser_video,
    extract_demo_kinematics,
    find_pair,
    load_model_predictions,
    load_test_metrics,
)
from rehab_motion.kinematics import ANGLE_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("REHAB_DEMO_DATA_ROOT", ROOT / "data"))
SAMPLE_ROOT = Path(os.environ.get("REHAB_DEMO_SAMPLE_ROOT", DATA_ROOT / "ucf101/sample"))
KIN_ROOT = (
    DATA_ROOT
    / "ucf101/full/derived/kinematics"
    / "mediapipe-0.10.35-lite-c0.50-angles2d-v1-v0.50"
)
RUN_DIR = Path(
    os.environ.get("REHAB_DEMO_RUN_DIR", KIN_ROOT / "learned" / "window-0.20-seed-42")
)
CACHE_ROOT = Path(
    os.environ.get("REHAB_DEMO_CACHE_ROOT", ROOT / "artifacts" / "streamlit-cache")
)
MODEL_LABELS = {
    "tcn": "TCN · strongest aggregate approximation",
    "gru": "GRU · recurrent approximation",
    "ridge": "Ridge · engineered pair features",
    "mean": "Mean · training-average baseline",
    "direct_dtw": "Direct DTW · target definition",
}

st.set_page_config(page_title="Movement Similarity · Research Demo", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #0c1513; color: #edf5f1; }
      [data-testid="stHeader"] { background: rgba(12,21,19,.7); }
      [data-testid="stSidebar"] { background: #101c19; }
      h1, h2, h3 { letter-spacing: -.025em; }
      .eyebrow { color:#82dfb6; font-size:.72rem; letter-spacing:.16em;
                 text-transform:uppercase; font-weight:650; }
      .subtle { color:#a9b8b2; max-width:880px; }
      .score-card { border:1px solid #29443a; border-radius:12px;
                    background:linear-gradient(145deg,#13241f,#101b18);
                    padding:1.1rem 1.25rem; margin:.4rem 0 1rem; }
      .score { color:#82dfb6; font-size:2.5rem; line-height:1.1;
               font-variant-numeric:tabular-nums; }
      .warning { border-left:3px solid #e4bd72; padding-left:1rem; color:#e8d7b7; }
      #MainMenu { visibility:hidden; }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">Extended research pipeline · held-out evidence</div>',
    unsafe_allow_html=True,
)
st.title("Two-video movement similarity")
st.markdown(
    '<p class="subtle">Compare two UCF101 test-set recordings of the same exercise. '
    "The score is a pose-derived engineering similarity to DTW—not correctness, "
    'diagnosis, recovery, pain, or return-to-play readiness.</p>',
    unsafe_allow_html=True,
)
st.warning(
    "These are not before/after-injury recordings. Source groups identify recording "
    "groups, not verified athlete identities. Similar viewpoints and lighting make a "
    "clearer demonstration but do not constitute clinical validation."
)

if not RUN_DIR.is_dir():
    st.error("The verified full-run artifacts are not installed locally.")
    st.code(
        "tar -xzf v3-streamlit-artifacts.tar.gz\n"
        "uv run streamlit run app/Home.py",
        language="bash",
    )
    st.stop()

clips = available_test_clips(SAMPLE_ROOT, data_root=DATA_ROOT)
if clips.empty:
    st.error("No locally available UCF101 test clips were found in the sample manifest.")
    st.stop()

with st.sidebar:
    st.markdown("### Comparison setup")
    exercise = st.selectbox("Exercise", sorted(clips["exercise"].unique()), key="exercise")
    exercise_clips = clips[clips["exercise"] == exercise].reset_index(drop=True)
    options = exercise_clips["clip_id"].tolist()
    labels = {
        row.clip_id: f"Group {row.group:02d} · clip {row.clip:02d}"
        for row in exercise_clips.itertuples()
    }
    reference_id = st.selectbox(
        "Reference video",
        options,
        format_func=lambda value: labels.get(value, str(value)),
        key=f"reference_{exercise}",
    )
    comparison_options = [item for item in options if item != reference_id]
    comparison_id = st.selectbox(
        "Comparison video",
        comparison_options,
        index=0,
        format_func=lambda value: labels.get(value, str(value)),
        key=f"comparison_{exercise}",
    )
    model = st.selectbox(
        "Similarity method", list(MODEL_LABELS), format_func=MODEL_LABELS.get
    )
    st.caption("All displayed predictions come from the frozen full-data Brev run.")

reference = exercise_clips[exercise_clips["clip_id"] == reference_id].iloc[0]
comparison = exercise_clips[exercise_clips["clip_id"] == comparison_id].iloc[0]
predictions = load_model_predictions(RUN_DIR, model)
pair = find_pair(predictions, reference_id, comparison_id)
reverse = pair["clip_a"] != reference_id
coverage_reference = pair["coverage_b" if reverse else "coverage_a"]
coverage_comparison = pair["coverage_a" if reverse else "coverage_b"]
frames_reference = pair["frames_b" if reverse else "frames_a"]
frames_comparison = pair["frames_a" if reverse else "frames_b"]

pair_tab, results_tab, method_tab = st.tabs(
    ["Pair explorer", "Held-out results", "How to read the score"]
)

with pair_tab:
    left, right = st.columns(2)
    for column, title, row, coverage, frames in (
        (left, "Reference", reference, coverage_reference, frames_reference),
        (right, "Comparison", comparison, coverage_comparison, frames_comparison),
    ):
        with column:
            st.markdown(f"#### {title} · group {row['group']:02d}")
            st.video(str(browser_video(Path(row["video_path"]), CACHE_ROOT / "videos")))
            st.caption(
                f"{row['clip_id']} · {frames} usable frames · "
                f"{coverage:.1%} valid-angle coverage"
            )

    st.markdown(f"### {MODEL_LABELS[model].split(' · ')[0]} result")
    if pair["status"] != "computed" or not np.isfinite(pair["predicted_similarity"]):
        st.markdown(
            f'<div class="warning"><strong>No score: {pair["status"]}</strong><br>'
            "The pair is retained for transparency. Low coverage or disjoint valid "
            "angle channels prevented a defined DTW target.</div>",
            unsafe_allow_html=True,
        )
    else:
        score = float(pair["predicted_similarity"])
        target = float(pair["target_similarity"])
        score_column, target_column, error_column, distance_column = st.columns(4)
        score_column.metric("Engineering similarity", f"{score:.3f}", help="Bounded from 0 to 1")
        target_column.metric("Direct-DTW target", f"{target:.3f}")
        error_column.metric("Absolute approximation error", f"{abs(score-target):.3f}")
        distance_column.metric("Normalized DTW distance", f"{pair['normalized_distance']:.3f}")
        st.progress(score)
        st.caption(
            "Higher means smaller normalized DTW distance under this representation. "
            "It is not a percentage of correct technique."
        )
        metrics = load_test_metrics(RUN_DIR, model)
        st.info(
            f"Held-out context for {model.upper()}: MAE {metrics['mae']:.4f} · "
            f"RMSE {metrics['rmse']:.4f} · support {metrics['support']} computed pairs · "
            f"{metrics['excluded_pairs']} excluded candidates."
        )

    st.divider()
    st.markdown("#### Inspect the observed joint angles")
    st.caption(
        "Optional local MediaPipe extraction. Native timing and missing observations are "
        "preserved; cached arrays are reused on subsequent views."
    )
    selected_angles = st.multiselect(
        "Angle series",
        list(ANGLE_NAMES),
        default=[
            "left_knee_angle_deg",
            "right_knee_angle_deg",
            "left_elbow_angle_deg",
            "right_elbow_angle_deg",
        ],
        format_func=lambda value: value.replace("_angle_deg", "").replace("_", " "),
    )
    analysis_key = f"{reference_id}--{comparison_id}"
    if st.button("Extract or resume angle inspection", type="primary"):
        from rehab_motion.mediapipe_adapter import MediaPipePoseDetector, prepare_pose_model

        model_path = prepare_pose_model(CACHE_ROOT / "models")["path"]

        def detector_factory() -> MediaPipePoseDetector:
            return MediaPipePoseDetector(model_path, 0.5)

        analyses = {}
        with st.spinner("Extracting both videos locally; the first run may take a minute…"):
            for clip_id, row in (
                (reference_id, reference),
                (comparison_id, comparison),
            ):
                analyses[clip_id] = extract_demo_kinematics(
                    Path(row["video_path"]), CACHE_ROOT / "kinematics", detector_factory
                )
        st.session_state["demo_analyses"] = {analysis_key: analyses}

    stored = st.session_state.get("demo_analyses", {}).get(analysis_key)
    if stored is not None:
        for clip_id, analysis in stored.items():
            st.caption(
                f"{clip_id}: {analysis['valid_angle_frames']}/{analysis['frames']} frames "
                f"with at least one valid angle ({analysis['valid_angle_coverage']:.1%})."
            )
        if selected_angles:
            figure, axes = plt.subplots(
                len(selected_angles), 1, figsize=(12, 2.5 * len(selected_angles)), sharex=False
            )
            axes = np.atleast_1d(axes)
            for axis, angle_name in zip(axes, selected_angles, strict=True):
                feature = ANGLE_NAMES.index(angle_name)
                for clip_id, color in ((reference_id, "#82dfb6"), (comparison_id, "#e4bd72")):
                    analysis = stored[clip_id]
                    axis.plot(
                        analysis["time_seconds"],
                        analysis["angles"][:, feature],
                        label=clip_id,
                        color=color,
                        linewidth=1.2,
                    )
                axis.set_ylabel("Degrees")
                axis.set_title(angle_name.replace("_angle_deg", "").replace("_", " "))
                axis.set_ylim(0, 180)
                axis.grid(alpha=0.15)
                axis.legend(loc="upper right", fontsize=8)
            axes[-1].set_xlabel("Native video time (seconds)")
            figure.tight_layout()
            st.pyplot(figure, clear_figure=True)
        st.caption(
            "Gaps are invalid or low-visibility observations, not interpolated motion. "
            "Different durations remain on their own native time axes."
        )

with results_tab:
    st.markdown("### Frozen full-data test results")
    import json

    all_metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
    rows = []
    for name in ("direct_dtw", "tcn", "gru", "ridge", "mean"):
        values = all_metrics[name]["test"]
        rows.append(
            {
                "Model": name,
                "MAE ↓": values["mae"],
                "RMSE ↓": values["rmse"],
                "Spearman ↑": values["spearman"],
                "ECE ↓": values["calibration_ece"],
                "Computed pairs": values["support"],
                "Excluded pairs": values["excluded_pairs"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Direct DTW has zero approximation error because it defines the regression target. "
        "These metrics do not measure agreement with clinicians or other experts."
    )
    failure_path = RUN_DIR / "failure_strata.csv"
    if failure_path.exists():
        failures = pd.read_csv(failure_path)
        selected = failures[
            (failures["split"] == "test")
            & (failures["model"] == model)
            & (failures["stratum"] == "exercise")
        ]
        st.markdown(f"#### {model.upper()} exercise-level behavior")
        st.dataframe(
            selected[["group", "support", "mae", "rmse", "bias", "spearman"]],
            hide_index=True,
            width="stretch",
        )

with method_tab:
    st.markdown("### What is being compared?")
    st.markdown(
        "MediaPipe produces 33 landmarks per decoded frame. Ten aspect-corrected 2D "
        "joint angles retain per-angle visibility validity. Training-only standardized "
        "angles enter shared-channel windowed DTW; its normalized distance becomes "
        "`similarity = exp(-distance)`. GRU and TCN approximate that value from angle "
        "sequences plus explicit validity masks."
    )
    st.markdown(
        "- **Reference/comparison:** arbitrary roles; pair lookup is symmetric.\n"
        "- **Held-out:** source groups 21–25 were not used to fit the models or scaler.\n"
        "- **Coverage:** perception quality, not movement quality.\n"
        "- **Same-group label:** an acquisition sanity check, not expert ground truth.\n"
        "- **Excluded pair:** no defined score; never silently replaced with zero.\n"
        "- **Temporal plots:** independent local inspection, not new research predictions."
    )
    st.info(
        "The strongest supported claim is that the shared TCN approximates pose-derived "
        "DTW similarity on unseen UCF101 source groups. Expert-labelled similarity and "
        "genuine longitudinal rehabilitation data remain future work."
    )
