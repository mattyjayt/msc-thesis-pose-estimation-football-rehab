"""Confidence-aware 2D joint angles and native-time movement series."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import sha256_file

ANGLE_DEFINITIONS = (
    ("left_shoulder", 23, 11, 13),
    ("right_shoulder", 24, 12, 14),
    ("left_elbow", 11, 13, 15),
    ("right_elbow", 12, 14, 16),
    ("left_hip", 11, 23, 25),
    ("right_hip", 12, 24, 26),
    ("left_knee", 23, 25, 27),
    ("right_knee", 24, 26, 28),
    ("left_ankle", 25, 27, 31),
    ("right_ankle", 26, 28, 32),
)
ANGLE_NAMES = tuple(f"{name}_angle_deg" for name, *_ in ANGLE_DEFINITIONS)


def compute_kinematics(
    landmarks: np.ndarray,
    *,
    width: int,
    height: int,
    time_seconds: np.ndarray,
    visibility_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute angles in aspect-corrected pixels; never fill invalid observations."""

    values = np.asarray(landmarks, dtype=np.float32)
    times = np.asarray(time_seconds, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (33, 4):
        raise ValueError("Landmarks must have shape [frames, 33, 4]")
    if times.shape != (len(values),) or np.any(np.diff(times) <= 0):
        raise ValueError("Time must be one-dimensional and strictly increasing")
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    pixels = values[:, :, :2].astype(np.float64) * np.asarray([width, height])
    angles = np.full((len(values), len(ANGLE_DEFINITIONS)), np.nan, dtype=np.float32)
    angle_valid = np.zeros(angles.shape, dtype=bool)
    for feature, (_, first, vertex, last) in enumerate(ANGLE_DEFINITIONS):
        required = values[:, [first, vertex, last], :]
        valid = (
            np.isfinite(required[:, :, :2]).all(axis=(1, 2))
            & (required[:, :, 3] >= visibility_threshold).all(axis=1)
        )
        left = pixels[:, first] - pixels[:, vertex]
        right = pixels[:, last] - pixels[:, vertex]
        denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        valid &= denominator > 1e-12
        cosine = np.divide(
            np.sum(left * right, axis=1),
            denominator,
            out=np.zeros(len(values), dtype=np.float64),
            where=denominator > 1e-12,
        )
        angles[valid, feature] = np.degrees(np.arccos(np.clip(cosine[valid], -1, 1)))
        angle_valid[valid, feature] = True

    velocity = np.full_like(angles, np.nan)
    if len(values) > 1:
        intervals = np.diff(times)
        consecutive = angle_valid[:-1] & angle_valid[1:] & (intervals[:, None] > 0)
        differences = (angles[1:] - angles[:-1]) / intervals[:, None]
        velocity[:-1][consecutive] = differences[consecutive]
    metadata = {
        "feature_names": list(ANGLE_NAMES),
        "velocity_names": [
            name.replace("angle_deg", "angular_velocity_deg_s") for name in ANGLE_NAMES
        ],
        "angle_valid": angle_valid,
        "visibility_threshold": visibility_threshold,
        "coordinate_space": "normalized_landmarks_scaled_to_source_pixels",
        "velocity_policy": "forward_difference_consecutive_valid_native_time",
    }
    return angles, velocity, metadata


def save_kinematics_overview(
    data_root: Path,
    index: pd.DataFrame,
    destination: Path,
) -> Path:
    """Plot coverage and representative native-time angles from saved arrays."""

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    if len(index) > 20:
        coverage = index.groupby("exercise")["valid_angle_coverage"].mean().sort_values()
        coverage_label = "Mean fraction by exercise"
    else:
        coverage = index.sort_values("valid_angle_coverage").set_index("clip_id")[
            "valid_angle_coverage"
        ]
        coverage_label = "Fraction of decoded frames"
    axes[0, 0].barh(coverage.index, coverage.values)
    axes[0, 0].set(
        title="Frames with at least one valid angle",
        xlabel=coverage_label,
        xlim=(0, 1.05),
    )
    feature_coverage = np.zeros(len(ANGLE_NAMES), dtype=np.float64)
    total_frames = 0
    for row in index.to_dict(orient="records"):
        with np.load(data_root / row["sequence_path"]) as saved:
            valid = np.asarray(saved["angle_valid"], dtype=bool)
        feature_coverage += valid.sum(axis=0)
        total_frames += len(valid)
    feature_coverage /= max(1, total_frames)
    labels = [name.replace("_angle_deg", "") for name in ANGLE_NAMES]
    axes[0, 1].barh(labels, feature_coverage)
    axes[0, 1].set(
        title="Per-angle valid coverage",
        xlabel="Fraction of decoded frames",
        xlim=(0, 1.05),
    )
    axes[0, 1].invert_yaxis()

    selected = index.sort_values("valid_angle_coverage", ascending=False).iloc[0]
    with np.load(data_root / selected["sequence_path"]) as saved:
        angles = np.asarray(saved["angles"], dtype=np.float32)
        times = np.asarray(saved["time_seconds"], dtype=np.float64)
    for name in ("left_hip", "right_hip", "left_knee", "right_knee"):
        feature = ANGLE_NAMES.index(f"{name}_angle_deg")
        axes[1, 0].plot(times, angles[:, feature], label=name)
    axes[1, 0].set(
        title=f"Representative angles: {selected['clip_id']}",
        xlabel="Native time (seconds)",
        ylabel="Degrees",
        ylim=(0, 180),
    )
    axes[1, 0].legend()
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0,
        1,
        "Validity contract\n\n"
        "• Angles use aspect-corrected 2D pixels.\n"
        "• Visibility below 0.50 invalidates dependent angles.\n"
        "• No interpolation or temporal resampling.\n"
        "• Angular velocity uses consecutive valid native-time frames.\n"
        "• Low coverage is a perception limitation, not technique quality.",
        va="top",
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def export_kinematics(
    data_root: Path,
    pose_root: Path,
    *,
    visibility_threshold: float = 0.5,
    progress: Any = None,
) -> dict[str, Any]:
    """Export canonical angle/velocity arrays, preserving every source clip."""

    pose_index = pd.read_parquet(pose_root / "pose_index.parquet")
    representation_id = f"angles2d-v1-v{visibility_threshold:.2f}"
    output_root = pose_root.parent.parent / "kinematics" / f"{pose_root.name}-{representation_id}"
    sequence_root = output_root / "sequences"
    sequence_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    processed = resumed = 0
    for position, row in enumerate(pose_index.to_dict(orient="records"), start=1):
        source_path = data_root / row["sequence_path"]
        source_hash = sha256_file(source_path)
        destination = sequence_root / f"{row['clip_id']}.npz"
        valid_frames = 0
        if destination.exists():
            with np.load(destination) as saved:
                matches = (
                    str(saved["representation_id"]) == representation_id
                    and str(saved["source_pose_sha256"]) == source_hash
                )
            if matches:
                with np.load(destination) as saved:
                    valid_frames = int(saved["angle_valid"].any(axis=1).sum())
                resumed += 1
            else:
                destination.unlink()
        if not destination.exists():
            with np.load(source_path) as pose:
                angles, velocity, metadata = compute_kinematics(
                    pose["landmarks"],
                    width=int(row["width"]),
                    height=int(row["height"]),
                    time_seconds=pose["time_seconds"],
                    visibility_threshold=visibility_threshold,
                )
                time_seconds = np.asarray(pose["time_seconds"], dtype=np.float64)
                detected = np.asarray(pose["detected"], dtype=bool)
                source_sha256 = str(pose["source_sha256"])
                extractor_id = str(pose["extractor_id"])
            valid_frames = int(metadata["angle_valid"].any(axis=1).sum())
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as output:
                np.savez_compressed(
                    output,
                    angles=angles,
                    angular_velocity=velocity,
                    angle_valid=metadata["angle_valid"],
                    time_seconds=time_seconds,
                    detected=detected,
                    feature_names=np.asarray(ANGLE_NAMES),
                    representation_id=representation_id,
                    source_pose_sha256=source_hash,
                    source_sha256=source_sha256,
                    extractor_id=extractor_id,
                )
            temporary.replace(destination)
            processed += 1
        coverage = valid_frames / int(row["frames"])
        rows.append(
            {
                "clip_id": row["clip_id"],
                "exercise": row["exercise"],
                "group": int(row["group"]),
                "clip": int(row["clip"]),
                "frames": int(row["frames"]),
                "valid_angle_frames": valid_frames,
                "valid_angle_coverage": coverage,
                "sequence_path": destination.relative_to(data_root).as_posix(),
                "source_pose_sha256": source_hash,
                "representation_id": representation_id,
                "source_quality_flag": row["quality_flag"],
            }
        )
        if progress:
            progress(f"[{position}/{len(pose_index)}] {row['clip_id']}: {coverage:.3f}")
    index = pd.DataFrame(rows)
    index.to_parquet(output_root / "kinematics_index.parquet", index=False)
    index.to_csv(output_root / "kinematics_index.csv", index=False)
    validation = {
        "clips": len(index),
        "frames": int(index["frames"].sum()),
        "valid_angle_frames": int(index["valid_angle_frames"].sum()),
        "processed": processed,
        "resumed": resumed,
        "representation_id": representation_id,
        "interpolation": False,
        "resampling": False,
        "angle_features": list(ANGLE_NAMES),
        "output_root": str(output_root),
    }
    write_json(output_root / "validation.json", validation)
    save_kinematics_overview(data_root, index, output_root / "kinematics_overview.png")
    return {"output_root": output_root, "index": index, "validation": validation}
