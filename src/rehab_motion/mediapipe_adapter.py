"""MediaPipe Tasks PoseLandmarker adapter using synchronous VIDEO mode."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np

from rehab_motion.data.download import download_file, sha256_file
from rehab_motion.pose import PoseDetection

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def detection_from_result(result: Any) -> PoseDetection:
    """Convert the first detected pose, preserving the documented 33-point order."""

    if not result.pose_landmarks:
        return PoseDetection.missing()
    normalized = np.asarray(
        [
            [point.x, point.y, point.z, point.visibility]
            for point in result.pose_landmarks[0]
        ],
        dtype=np.float32,
    )
    world = np.asarray(
        [
            [point.x, point.y, point.z, point.visibility]
            for point in result.pose_world_landmarks[0]
        ],
        dtype=np.float32,
    )
    return PoseDetection(normalized, world)


class MediaPipePoseDetector:
    """Stateful per-video detector; timestamps must be strictly increasing."""

    def __init__(self, model_path: Path, minimum_confidence: float = 0.5) -> None:
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=minimum_confidence,
            min_pose_presence_confidence=minimum_confidence,
            min_tracking_confidence=minimum_confidence,
            output_segmentation_masks=False,
        )
        self.landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> PoseDetection:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return detection_from_result(self.landmarker.detect_for_video(image, timestamp_ms))

    def close(self) -> None:
        self.landmarker.close()

    def __enter__(self) -> MediaPipePoseDetector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def prepare_pose_model(cache_root: Path) -> dict[str, Any]:
    """Download and checksum the official lite model once."""

    model_path = download_file(POSE_MODEL_URL, cache_root / "models" / "pose_landmarker_lite.task")
    return {
        "path": model_path,
        "url": POSE_MODEL_URL,
        "sha256": sha256_file(model_path),
        "mediapipe_version": version("mediapipe"),
        "delegate": "CPU",
        "model_variant": "pose_landmarker_lite_float16_v1",
    }
