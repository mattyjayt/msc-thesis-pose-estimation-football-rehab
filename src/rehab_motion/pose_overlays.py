"""Selected pose overlays and dataset-quality visualizations."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


def draw_pose_overlay(
    frame: np.ndarray,
    landmarks: np.ndarray,
    minimum_visibility: float = 0.5,
    line_color: tuple[int, int, int] = (255, 128, 0),
    point_color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw finite, visible landmarks on a copy; missing frames remain unchanged."""

    output = frame.copy()
    if landmarks.shape != (33, 4):
        raise ValueError("Overlay landmarks must have shape (33, 4)")
    height, width = frame.shape[:2]
    visible = (
        np.isfinite(landmarks).all(axis=1)
        & (landmarks[:, 3] >= minimum_visibility)
    )
    points = {
        index: (round(landmarks[index, 0] * width), round(landmarks[index, 1] * height))
        for index in range(33)
        if visible[index]
    }
    radius = max(2, round(min(height, width) / 180))
    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(output, points[start], points[end], line_color, 2, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(output, point, radius, point_color, -1, cv2.LINE_AA)
    return output


def export_pose_overlay(data_root: Path, run_dir: Path, clip_id: str) -> Path:
    """Render one full source clip with its saved pose, without rerunning inference."""

    index = pd.read_parquet(run_dir / "pose_index.parquet")
    matches = index[(index["clip_id"] == clip_id) & (index["status"] == "processed")]
    if len(matches) != 1:
        raise ValueError(f"Expected one processed clip named {clip_id}, found {len(matches)}")
    row = matches.iloc[0]
    capture = cv2.VideoCapture(str(data_root / row["source_path"]))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode source video: {row['source_path']}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path = run_dir / "overlays" / f"{clip_id}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), float(row["fps"]), (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot create overlay video: {temporary}")

    try:
        with np.load(data_root / row["sequence_path"]) as saved:
            landmarks = saved["landmarks"].copy()
        frame_index = 0
        while True:
            decoded, frame = capture.read()
            if not decoded:
                break
            if frame_index >= len(landmarks):
                raise ValueError("Source video has more frames than its pose sequence")
            output = draw_pose_overlay(frame, landmarks[frame_index])
            cv2.putText(
                output,
                f"{clip_id} | frame {frame_index}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(output)
            frame_index += 1
        if frame_index != len(landmarks):
            raise ValueError("Source video and pose sequence frame counts differ")
    finally:
        capture.release()
        writer.release()
    temporary.replace(output_path)
    return output_path


def save_quality_overview(run_dir: Path) -> Path:
    """Plot detection coverage and visibility without excluding difficult clips."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    index = pd.read_parquet(run_dir / "pose_index.parquet")
    successful = index[index["status"] == "processed"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    if successful.empty:
        axes[0, 0].text(0.5, 0.5, "No successfully processed clips", ha="center")
    else:
        successful.boxplot(column="detection_rate", by="exercise", ax=axes[0, 0])
        axes[0, 0].set_ylim(-0.05, 1.05)
        counts = successful.groupby("exercise").size()
        axes[0, 0].set_xticks(
            range(1, len(counts) + 1),
            labels=[f"{exercise}\n(n={count})" for exercise, count in counts.items()],
        )
        axes[0, 0].set_xlabel("Exercise")
        axes[0, 0].set_ylabel("Detected-frame fraction")
        axes[0, 0].set_title("Coverage by exercise")
        axes[0, 0].tick_params(axis="x", rotation=20)
        axes[0, 1].hist(
            successful["detection_rate"], bins=np.linspace(0, 1, 11), color="#2a9d8f"
        )
        axes[0, 1].set_xlim(-0.05, 1.05)
        axes[0, 1].set_ylim(
            0, max(2, int(successful["detection_rate"].value_counts().max())) + 1
        )
        axes[0, 1].yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        axes[0, 1].set_xlabel("Detected-frame fraction")
        axes[0, 1].set_ylabel("Clips")
        axes[0, 1].set_title("Pose coverage distribution")
        scatter = axes[1, 0].scatter(
            successful["frames"],
            successful["detection_rate"],
            c=successful["mean_visibility"],
            cmap="viridis",
            vmin=0,
            vmax=1,
            alpha=0.75,
        )
        axes[1, 0].set_ylim(-0.05, 1.05)
        axes[1, 0].set_xlabel("Decoded frames")
        axes[1, 0].set_ylabel("Detected-frame fraction")
        axes[1, 0].set_title("Coverage by sequence length")
        figure.colorbar(scatter, ax=axes[1, 0], label="Mean landmark visibility")
        successful["quality_flag"].value_counts().plot.bar(
            ax=axes[1, 1], color="#457b9d"
        )
        axes[1, 1].set_ylim(0, int(successful["quality_flag"].value_counts().max()) + 1)
        axes[1, 1].set_xlabel("Quality flag (reporting only)")
        axes[1, 1].set_ylabel("Clips")
        axes[1, 1].yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        axes[1, 1].set_title("No clips silently excluded")
        axes[1, 1].tick_params(axis="x", rotation=0)
    figure.suptitle("MediaPipe pose quality")
    figure.tight_layout()
    destination = run_dir / "quality_overview.png"
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination
