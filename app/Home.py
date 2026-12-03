"""Explore verified held-out two-video similarity predictions."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from rehab_motion.demo import (
    available_test_clips,
    browser_video,
    demo_overlay_video,
    extract_demo_kinematics,
    find_pair,
    load_model_predictions,
    load_test_metrics,
    synchronized_player_html,
)
from rehab_motion.dtw import trace_dtw_path
from rehab_motion.kinematics import ANGLE_NAMES
from rehab_motion.pose_overlays import draw_pose_overlay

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
    st.html(
        synchronized_player_html(
            browser_video(Path(reference["video_path"]), CACHE_ROOT / "videos"),
            browser_video(Path(comparison["video_path"]), CACHE_ROOT / "videos"),
            f"Reference · group {reference['group']:02d}",
            f"Comparison · group {comparison['group']:02d}",
        ),
        unsafe_allow_javascript=True,
    )
    left, right = st.columns(2)
    left.caption(
        f"{reference_id} · {frames_reference} usable frames · "
        f"{coverage_reference:.1%} valid-angle coverage"
    )
    right.caption(
        f"{comparison_id} · {frames_comparison} usable frames · "
        f"{coverage_comparison:.1%} valid-angle coverage"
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
        pair_key = f"{model}:{reference_id}--{comparison_id}"
        previous = st.session_state.get("last_scored_pair")
        score_delta = None
        if previous is not None and previous["key"] != pair_key:
            change = score - previous["score"]
            direction = "increase" if change >= 0 else "decrease"
            score_delta = f"{change:+.3f} · {direction} from previous pair"
        score_column, target_column, error_column, distance_column = st.columns(4)
        score_column.metric(
            "Engineering similarity",
            f"{score:.3f}",
            delta=score_delta,
            help="Bounded from 0 to 1; delta refers only to the previously selected pair",
        )
        target_column.metric("Direct-DTW target", f"{target:.3f}")
        error_column.metric("Absolute approximation error", f"{abs(score-target):.3f}")
        distance_column.metric("Normalized DTW distance", f"{pair['normalized_distance']:.3f}")
        st.progress(score)
        st.session_state["last_scored_pair"] = {"key": pair_key, "score": score}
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
    if st.button("Prepare pose overlays & angle inspection", type="primary"):
        from rehab_motion.mediapipe_adapter import MediaPipePoseDetector, prepare_pose_model

        model_path = prepare_pose_model(CACHE_ROOT / "models")["path"]

        def detector_factory() -> MediaPipePoseDetector:
            return MediaPipePoseDetector(model_path, 0.5)

        analyses = {}
        overlays = {}
        with st.spinner(
            "Extracting poses and rendering both videos locally; this may take a minute…"
        ):
            for role, clip_id, row in (
                ("reference", reference_id, reference),
                ("comparison", comparison_id, comparison),
            ):
                analyses[clip_id] = extract_demo_kinematics(
                    Path(row["video_path"]), CACHE_ROOT / "kinematics", detector_factory
                )
                overlays[clip_id] = demo_overlay_video(
                    Path(row["video_path"]),
                    CACHE_ROOT / "overlays",
                    analyses[clip_id]["landmarks"],
                    role,
                )
        st.session_state["demo_analyses"] = {analysis_key: analyses}
        st.session_state["demo_overlays"] = {analysis_key: overlays}

    stored = st.session_state.get("demo_analyses", {}).get(analysis_key)
    stored_overlays = st.session_state.get("demo_overlays", {}).get(analysis_key)
    if stored is not None:
        for clip_id, analysis in stored.items():
            st.caption(
                f"{clip_id}: {analysis['valid_angle_frames']}/{analysis['frames']} frames "
                f"with at least one valid angle ({analysis['valid_angle_coverage']:.1%})."
            )
        if stored_overlays is not None:
            st.markdown("#### Pose-overlay playback")
            st.html(
                synchronized_player_html(
                    stored_overlays[reference_id],
                    stored_overlays[comparison_id],
                    f"Reference · {reference_id}",
                    f"Comparison · {comparison_id}",
                ),
                unsafe_allow_javascript=True,
            )
            st.caption(
                "Mint landmarks belong to the reference; amber landmarks belong to the comparison. "
                "Only saved, visible pose detections are drawn."
            )
            st.markdown("#### Frame-by-frame 2D skeletons")
            for role, clip_id, title in (
                ("reference", reference_id, "Reference"),
                ("comparison", comparison_id, "Comparison"),
            ):
                analysis = stored[clip_id]
                frame_index = st.slider(
                    f"{title} skeleton frame",
                    0,
                    len(analysis["landmarks"]) - 1,
                    len(analysis["landmarks"]) // 2,
                    key=f"skeleton-{analysis_key}-{role}",
                )
                landmarks = analysis["landmarks"][frame_index]
                visible = (
                    np.isfinite(landmarks[:, :2]).all(axis=1) & (landmarks[:, 3] >= 0.5)
                )
                if visible.any():
                    colour = (182, 223, 130) if role == "reference" else (114, 189, 228)
                    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
                    skeleton = draw_pose_overlay(
                        canvas, landmarks, line_color=colour, point_color=colour
                    )
                    st.image(
                        skeleton[..., ::-1],
                        caption=f"{title} · frame {frame_index} · saved 2D pose",
                        width="content",
                    )
                else:
                    st.info(f"{title}: no visible pose in frame {frame_index}; nothing is imputed.")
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
            scaler_path = KIN_ROOT / "scaler.json"
            if scaler_path.exists():
                scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
                mean = np.asarray(scaler["mean"], dtype=np.float64)
                scale = np.asarray(scaler["scale"], dtype=np.float64)
                try:
                    alignment = trace_dtw_path(
                        (stored[reference_id]["angles"] - mean) / scale,
                        (stored[comparison_id]["angles"] - mean) / scale,
                        window_fraction=0.2,
                    )
                except ValueError as error:
                    st.info(f"Aligned angle differences unavailable: {error}")
                else:
                    left_indices = alignment["left_indices"]
                    right_indices = alignment["right_indices"]
                    st.markdown("#### DTW-aligned angle difference")
                    difference_figure, difference_axes = plt.subplots(
                        len(selected_angles),
                        1,
                        figsize=(12, 2.5 * len(selected_angles)),
                        sharex=True,
                    )
                    difference_axes = np.atleast_1d(difference_axes)
                    for axis, angle_name in zip(
                        difference_axes, selected_angles, strict=True
                    ):
                        feature = ANGLE_NAMES.index(angle_name)
                        difference = (
                            stored[reference_id]["angles"][left_indices, feature]
                            - stored[comparison_id]["angles"][right_indices, feature]
                        )
                        axis.plot(difference, color="#e06c75", linewidth=1.2)
                        axis.axhline(0, color="#a9b8b2", linewidth=0.8, alpha=0.5)
                        axis.set_ylabel("Reference − comparison (°)")
                        axis.set_title(angle_name.replace("_angle_deg", "").replace("_", " "))
                        axis.grid(alpha=0.15)
                    difference_axes[-1].set_xlabel("DTW path step (matched movement phase)")
                    difference_figure.tight_layout()
                    st.pyplot(difference_figure, clear_figure=True)
                    st.caption(
                        "Positive values mean the reference angle is larger; negative values mean "
                        "it is smaller. Gaps mean at least one matched angle was not observed. "
                        "These signed differences describe movement, not better or worse technique."
                    )
        st.caption(
            "Gaps are invalid or low-visibility observations, not interpolated motion. "
            "Different durations remain on their own native time axes."
        )

with results_tab:
    st.markdown("### Frozen full-data test results")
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
    st.markdown("### From video to similarity, in plain English")
    st.markdown(
        "Imagine two people performing a squat. One descends quickly; the other pauses halfway. "
        "Each frame gives us joint positions, which become a sequence of angle measurements—a "
        "**time series**. A knee-angle series might read 170°, 140°, 95°, 130°, 170° as the "
        "person bends and stands."
    )
    st.markdown(
        "- **Unknown, not invented:** interpolation would fill a missed angle with a guess. "
        "We keep a gap and a validity mask so the model knows it was not observed.\n"
        "- **Why windows leaked:** neighbouring 30-frame windows shared frames. Putting those "
        "related windows in train and test could let a model recognize footage instead of "
        "generalizing. We separate source groups before making any pairs.\n"
        "- **What DTW does:** Dynamic Time Warping matches movement phases—the bottom of one "
        "squat to the bottom of another—even when their frame numbers and speeds differ.\n"
        "- **Shared encoder:** both videos pass through the same neural network. Their learned "
        "representations are compared symmetrically, like the two branches of a Siamese network.\n"
        "- **Features:** angles describe the posture directly. Derived velocities and "
        "engineered summaries can help some models, but the original study found no consistent "
        "derived-feature benefit, so extra features are not assumed to be better.\n"
        "- **V1 versus this version:** V1 modelled short-window degradation by exercise. This "
        "version estimates whole-video DTW similarity. Their MAE/RMSE values are not a leaderboard."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": "LSTM",
                    "Simple intuition": "A notebook with explicit long- and short-term memory",
                },
                {
                    "Model": "GRU",
                    "Simple intuition": "A smaller notebook with fewer memory controls",
                },
                {
                    "Model": "TCN",
                    "Simple intuition": "Filters read several neighbouring time steps in parallel",
                },
            ]
        ),
        hide_index=True,
        width="stretch",
    )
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
