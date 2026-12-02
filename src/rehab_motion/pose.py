"""Canonical pose-sequence storage with explicit missing detections."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np
import pandas as pd

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import sha256_file

LANDMARK_COUNT = 33
LANDMARK_CHANNELS = 4


@dataclass(frozen=True)
class PoseDetection:
    """Normalized image landmarks and metre-scale world landmarks for one frame."""

    landmarks: np.ndarray
    world_landmarks: np.ndarray

    def __post_init__(self) -> None:
        for name, values in (
            ("landmarks", self.landmarks),
            ("world_landmarks", self.world_landmarks),
        ):
            if values.shape != (LANDMARK_COUNT, LANDMARK_CHANNELS):
                raise ValueError(f"{name} must have shape (33, 4), got {values.shape}")

    @classmethod
    def missing(cls) -> PoseDetection:
        values = np.zeros((LANDMARK_COUNT, LANDMARK_CHANNELS), dtype=np.float32)
        values[:, :3] = np.nan
        return cls(values, values.copy())


def write_pose_sequence(
    destination: Path,
    detections: list[PoseDetection],
    timestamps_ms: list[int],
    source_sha256: str,
    extractor_id: str,
) -> None:
    """Atomically save one sequence without interpolation or timestamp resampling."""

    if len(detections) != len(timestamps_ms):
        raise ValueError("Detections and timestamps must have equal lengths")
    if not detections:
        raise ValueError("A pose sequence requires at least one decoded frame")
    times = np.asarray(timestamps_ms, dtype=np.int64)
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Pose timestamps must be non-negative and strictly increasing")

    landmarks = np.stack([item.landmarks for item in detections]).astype(np.float32)
    world = np.stack([item.world_landmarks for item in detections]).astype(np.float32)
    detected = np.asarray(
        [not np.isnan(item.landmarks[:, :3]).all() for item in detections], dtype=bool
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(
            output,
            landmarks=landmarks,
            world_landmarks=world,
            detected=detected,
            time_seconds=times.astype(np.float64) / 1000.0,
            source_sha256=source_sha256,
            extractor_id=extractor_id,
        )
    temporary.replace(destination)


class FrameDetector(Protocol):
    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> PoseDetection: ...


def extract_video_pose(
    video_path: Path,
    destination: Path,
    detector: FrameDetector,
    source_sha256: str,
    extractor_id: str,
) -> dict[str, Any]:
    """Decode every frame in order and save synchronous VIDEO-mode detections."""

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f"Video has invalid native FPS ({fps}): {video_path}")

    detections: list[PoseDetection] = []
    timestamps_ms: list[int] = []
    width = 0
    height = 0
    try:
        while True:
            decoded, frame = capture.read()
            if not decoded:
                break
            height, width = frame.shape[:2]
            timestamp_ms = round(len(timestamps_ms) / fps * 1000)
            if timestamps_ms and timestamp_ms <= timestamps_ms[-1]:
                timestamp_ms = timestamps_ms[-1] + 1
            timestamps_ms.append(timestamp_ms)
            detections.append(
                detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), timestamp_ms)
            )
    finally:
        capture.release()

    if not detections:
        raise ValueError(f"Video contains no decodable frames: {video_path}")
    write_pose_sequence(
        destination, detections, timestamps_ms, source_sha256, extractor_id
    )
    detected_frames = sum(
        not np.isnan(item.landmarks[:, :3]).all() for item in detections
    )
    return {
        "frames": len(detections),
        "detected_frames": detected_frames,
        "detection_rate": detected_frames / len(detections),
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": timestamps_ms[-1] / 1000,
    }


def _pose_quality(sequence_path: Path) -> dict[str, float | int | str]:
    with np.load(sequence_path) as saved:
        landmarks = saved["landmarks"]
        detected = saved["detected"]
        detected_count = int(detected.sum())
        visibility = landmarks[detected, :, 3] if detected_count else np.asarray([])
        detection_rate = detected_count / len(detected)
        return {
            "detected_frames": detected_count,
            "detection_rate": detection_rate,
            "mean_visibility": float(visibility.mean()) if visibility.size else 0.0,
            "low_visibility_fraction": (
                float((visibility < 0.5).mean()) if visibility.size else 1.0
            ),
            "quality_flag": (
                "no_detection"
                if detected_count == 0
                else "low_detection"
                if detection_rate < 0.8
                else "ok"
            ),
        }


def _save_pose_index(output_root: Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    index = pd.DataFrame(rows)
    csv_temporary = output_root / "pose_index.csv.tmp"
    parquet_temporary = output_root / "pose_index.parquet.tmp"
    index.to_csv(csv_temporary, index=False)
    index.to_parquet(parquet_temporary, index=False)
    csv_temporary.replace(output_root / "pose_index.csv")
    parquet_temporary.replace(output_root / "pose_index.parquet")
    return index


def select_bounded_clips(clips: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select a stable round-robin subset so a smoke run covers every exercise."""

    if limit < 1:
        raise ValueError("Pose extraction limit must be at least one")
    by_exercise: dict[str, list[dict[str, Any]]] = {}
    for clip in sorted(clips, key=lambda item: item["clip_id"]):
        by_exercise.setdefault(clip["exercise"], []).append(clip)
    selected: list[dict[str, Any]] = []
    for offset in range(max(len(items) for items in by_exercise.values())):
        for exercise in sorted(by_exercise):
            items = by_exercise[exercise]
            if offset < len(items):
                selected.append(items[offset])
                if len(selected) == limit:
                    return selected
    return selected


def extract_pose_dataset(
    data_root: Path,
    profile: Literal["sample", "full"],
    detector_factory: Callable[[], AbstractContextManager[FrameDetector]],
    extractor_metadata: dict[str, Any],
    progress: Callable[[str], None] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Extract or resume every manifest clip, saving the index after each clip."""

    import json
    import re

    dataset_root = data_root / "ucf101" / profile
    manifest_path = dataset_root / "manifest.json"
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    extractor_id = str(extractor_metadata["extractor_id"])
    output_name = re.sub(r"[^a-zA-Z0-9_.-]+", "-", extractor_id)
    output_root = dataset_root / "derived" / "pose" / output_name
    sequence_root = output_root / "sequences"
    sequence_root.mkdir(parents=True, exist_ok=True)
    index_path = output_root / "pose_index.parquet"
    cached = pd.read_parquet(index_path) if index_path.exists() else pd.DataFrame()
    cached_by_id = (
        {row["clip_id"]: row for _, row in cached.iterrows()} if not cached.empty else {}
    )
    rows: list[dict[str, Any]] = []
    processed = 0
    resumed = 0
    clips = sorted(source_manifest["clips"], key=lambda item: item["clip_id"])
    if limit is not None:
        clips = select_bounded_clips(clips, limit)

    for position, clip in enumerate(clips, start=1):
        clip_id = clip["clip_id"]
        sequence_path = sequence_root / f"{clip_id}.npz"
        old = cached_by_id.get(clip_id)
        if (
            old is not None
            and old.get("source_sha256") == clip["sha256"]
            and old.get("extractor_id") == extractor_id
            and old.get("status") == "processed"
            and (data_root / old["sequence_path"]).is_file()
        ):
            rows.append(old.to_dict())
            resumed += 1
            if progress:
                progress(f"[{position}/{len(clips)}] resumed {clip_id}")
            _save_pose_index(output_root, rows)
            continue

        row: dict[str, Any] = {
            key: clip[key] for key in ("clip_id", "exercise", "group", "clip")
        }
        row.update(
            {
                "source_path": clip["relative_path"],
                "source_sha256": clip["sha256"],
                "extractor_id": extractor_id,
                "status": "processed",
            }
        )
        try:
            with detector_factory() as detector:
                result = extract_video_pose(
                    data_root / clip["relative_path"],
                    sequence_path,
                    detector,
                    clip["sha256"],
                    extractor_id,
                )
            row.update(result)
            row.update(_pose_quality(sequence_path))
            row["sequence_path"] = str(sequence_path.relative_to(data_root))
            processed += 1
        except Exception as error:
            row.update({"status": "failed", "error": str(error)})
        rows.append(row)
        _save_pose_index(output_root, rows)
        if progress:
            progress(f"[{position}/{len(clips)}] {row['status']} {clip_id}")

    index = _save_pose_index(output_root, rows)
    failures = int((index["status"] == "failed").sum())
    successful = index[index["status"] == "processed"]
    summary: dict[str, Any] = {
        "profile": profile,
        "clips": len(index),
        "processed": processed,
        "resumed": resumed,
        "failures": failures,
        "frames": int(successful["frames"].sum()),
        "detected_frames": int(successful["detected_frames"].sum()),
        "no_detection_clips": int((successful["quality_flag"] == "no_detection").sum()),
        "low_detection_clips": int((successful["quality_flag"] == "low_detection").sum()),
        "output_root": output_root,
    }
    write_json(
        output_root / "schema.json",
        {
            "schema_version": 1,
            "landmarks": "float32 [frames, 33, 4]: normalized x, y, z, visibility",
            "world_landmarks": "float32 [frames, 33, 4]: metre x, y, z, visibility",
            "time_seconds": "float64 [frames], reconstructed from native FPS",
            "detected": "bool [frames]",
            "missing_policy": "NaN coordinates and zero visibility; no interpolation",
            "landmark_order": "MediaPipe PoseLandmarker documented indices 0 through 32",
        },
    )
    write_json(
        output_root / "manifest.json",
        {
            **extractor_metadata,
            "source_manifest": str(manifest_path.relative_to(data_root)),
            "source_manifest_sha256": sha256_file(manifest_path),
            "clip_count": len(index),
        },
    )
    write_json(
        output_root / "validation.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in summary.items()},
    )
    from rehab_motion.pose_overlays import save_quality_overview

    save_quality_overview(output_root)
    return summary
