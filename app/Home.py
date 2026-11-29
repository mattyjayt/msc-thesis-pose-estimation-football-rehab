"""Local Streamlit artifact browser; no hosted Streamlit service is required."""

from pathlib import Path

import pandas as pd
import streamlit as st

from rehab_motion.artifacts import discover_runs
from rehab_motion.config import ProjectPaths

st.set_page_config(page_title="Rehab Motion", layout="wide")
st.title("Rehab Motion — experiment artifacts")
st.caption("Local run browser. Clinical interpretation is out of scope for these experiments.")

project_root = Path(__file__).resolve().parents[1]
paths = ProjectPaths.from_environment(project_root)
runs = discover_runs(paths.artifact_root)

st.sidebar.text(f"Artifact root\n{paths.artifact_root}")

if not runs:
    st.info("No runs yet. Execute `uv run rehab-motion init` to create a workspace-check run.")
else:
    st.subheader("Runs")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "name": run.get("name"),
                    "created_at": run.get("created_at"),
                    "status": run.get("status"),
                    **run.get("metrics", {}),
                }
                for run in runs
            ]
        ),
        use_container_width=True,
    )

    selected = st.selectbox(
        "Inspect run",
        runs,
        format_func=lambda run: f"{run.get('name', 'run')} — {run.get('created_at', '')}",
    )
    run_dir = Path(selected["path"])
    st.code(str(run_dir))
    st.json(selected.get("metrics", {}), expanded=False)

    raw_video = run_dir / "videos" / "raw.mp4"
    overlay_video = run_dir / "videos" / "overlay.mp4"
    if raw_video.exists() or overlay_video.exists():
        st.subheader("Video comparison")
        raw_column, overlay_column = st.columns(2)
        with raw_column:
            st.markdown("**Raw**")
            if raw_video.exists():
                st.video(str(raw_video))
        with overlay_column:
            st.markdown("**Selected overlay**")
            if overlay_video.exists():
                st.video(str(overlay_video))
    else:
        st.caption("No selected raw/overlay MP4 pair has been exported for this run.")

    plots = sorted((run_dir / "plots").glob("*.png"))
    if plots:
        st.subheader("Plots")
        st.image([str(plot) for plot in plots], caption=[plot.name for plot in plots])
