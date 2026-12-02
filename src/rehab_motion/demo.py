"""Artifact-driven helpers for the two-video research demonstration."""

from __future__ import annotations

import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import sha256_file
from rehab_motion.kinematics import compute_kinematics
from rehab_motion.pose import extract_video_pose

DEMO_MODELS = ("direct_dtw", "tcn", "gru", "ridge", "mean")


def browser_video(video_path: Path, cache_root: Path) -> Path:
    """Transcode a source once to browser-compatible H.264 without altering the original."""

    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / f"{video_path.stem}-{sha256_file(video_path)[:16]}.mp4"
    if destination.exists():
        return destination
    temporary = destination.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Browser video conversion failed: {result.stderr.strip()}")
    temporary.replace(destination)
    return destination


def available_test_clips(dataset_root: Path, data_root: Path | None = None) -> pd.DataFrame:
    """List locally available UCF test clips without assuming performer identity."""

    source_root = data_root or dataset_root
    manifest_path = dataset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for clip in manifest["clips"]:
        path = source_root / clip["relative_path"]
        if 21 <= int(clip["group"]) <= 25 and path.is_file():
            rows.append({**clip, "video_path": str(path)})
    columns = ["clip_id", "exercise", "group", "clip", "relative_path", "video_path"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["exercise", "group", "clip"]
    ).reset_index(drop=True)


def load_model_predictions(run_dir: Path, model: str) -> pd.DataFrame:
    """Load one full-run held-out prediction table, including excluded pairs."""

    if model not in DEMO_MODELS:
        raise ValueError(f"Unknown demonstration model: {model}")
    path = run_dir / "predictions" / f"{model}_test.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing full-run test predictions: {path}")
    return pd.read_parquet(path)


def find_pair(predictions: pd.DataFrame, clip_a: str, clip_b: str) -> pd.Series:
    """Find an unordered pair exactly once; never substitute a different pair."""

    matches = predictions[
        ((predictions["clip_a"] == clip_a) & (predictions["clip_b"] == clip_b))
        | ((predictions["clip_a"] == clip_b) & (predictions["clip_b"] == clip_a))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"No held-out prediction exists for {clip_a} and {clip_b}; "
            "select two different test clips from the same exercise."
        )
    return matches.iloc[0]


def load_test_metrics(run_dir: Path, model: str) -> dict[str, Any]:
    """Read held-out aggregate metrics from the selected full-run artifact."""

    path = run_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing full-run metrics: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return dict(metrics[model]["test"])


def extract_demo_kinematics(
    video_path: Path,
    cache_root: Path,
    detector_factory: Any,
) -> dict[str, Any]:
    """Extract one video on demand and resume only a matching source/cache pair."""

    source_hash = sha256_file(video_path)
    cache_dir = cache_root / f"{video_path.stem}-{source_hash[:16]}"
    pose_path = cache_dir / "pose.npz"
    kinematics_path = cache_dir / "kinematics.npz"
    metadata_path = cache_dir / "metadata.json"
    if not (pose_path.exists() and kinematics_path.exists() and metadata_path.exists()):
        with detector_factory() as detector:
            extractor_id = f"mediapipe-{version('mediapipe')}-lite-c0.50"
            video = extract_video_pose(
                video_path,
                pose_path,
                detector,
                source_sha256=source_hash,
                extractor_id=extractor_id,
            )
        with np.load(pose_path) as pose:
            angles, velocity, kinematic_metadata = compute_kinematics(
                pose["landmarks"],
                width=int(video["width"]),
                height=int(video["height"]),
                time_seconds=pose["time_seconds"],
            )
            detected = pose["detected"].copy()
            time_seconds = pose["time_seconds"].copy()
        np.savez_compressed(
            kinematics_path,
            angles=angles,
            angular_velocity=velocity,
            angle_valid=kinematic_metadata["angle_valid"],
            time_seconds=time_seconds,
            detected=detected,
        )
        write_json(
            metadata_path,
            {
                **video,
                "source_sha256": source_hash,
                "valid_angle_frames": int(kinematic_metadata["angle_valid"].any(axis=1).sum()),
            },
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(kinematics_path) as saved:
        return {
            **metadata,
            **{name: saved[name].copy() for name in saved.files},
            "valid_angle_coverage": metadata["valid_angle_frames"] / metadata["frames"],
        }
