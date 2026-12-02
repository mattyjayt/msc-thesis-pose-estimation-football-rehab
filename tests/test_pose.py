from pathlib import Path

import numpy as np

from rehab_motion.data.download import sha256_file
from rehab_motion.pose import (
    PoseDetection,
    extract_pose_dataset,
    extract_video_pose,
    select_bounded_clips,
    write_pose_sequence,
)


def test_missing_pose_is_saved_without_fabricated_coordinates(tmp_path: Path) -> None:
    detected = np.full((33, 4), 0.25, dtype=np.float32)
    missing = PoseDetection.missing()
    destination = tmp_path / "sequence.npz"

    write_pose_sequence(
        destination,
        detections=[PoseDetection(detected, detected), missing],
        timestamps_ms=[0, 40],
        source_sha256="source-hash",
        extractor_id="test-extractor",
    )

    with np.load(destination) as saved:
        assert saved["landmarks"].shape == (2, 33, 4)
        assert saved["landmarks"].dtype == np.float32
        np.testing.assert_array_equal(saved["landmarks"][0], detected)
        assert np.isnan(saved["landmarks"][1, :, :3]).all()
        np.testing.assert_array_equal(saved["landmarks"][1, :, 3], 0)
        np.testing.assert_array_equal(saved["detected"], [True, False])
        np.testing.assert_allclose(saved["time_seconds"], [0.0, 0.04])
        assert saved["source_sha256"].item() == "source-hash"


def test_video_extraction_decodes_every_frame_with_monotonic_native_time(
    tmp_path: Path,
) -> None:
    import cv2

    video_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48)
    )
    for index in range(3):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()

    class StubDetector:
        def __init__(self) -> None:
            self.timestamps: list[int] = []

        def detect(self, rgb: np.ndarray, timestamp_ms: int) -> PoseDetection:
            assert rgb.shape == (48, 64, 3)
            self.timestamps.append(timestamp_ms)
            values = np.full((33, 4), 0.5, dtype=np.float32)
            return PoseDetection.missing() if timestamp_ms == 40 else PoseDetection(values, values)

    detector = StubDetector()
    result = extract_video_pose(
        video_path,
        tmp_path / "pose.npz",
        detector=detector,
        source_sha256="tiny-hash",
        extractor_id="stub-v1",
    )

    assert detector.timestamps == [0, 40, 80]
    assert result["frames"] == 3
    assert result["detected_frames"] == 2
    assert result["fps"] == 25.0
    with np.load(tmp_path / "pose.npz") as saved:
        np.testing.assert_array_equal(saved["detected"], [True, False, True])
        np.testing.assert_allclose(saved["time_seconds"], [0.0, 0.04, 0.08])


def test_bounded_selection_covers_every_exercise_before_adding_second_clips() -> None:
    clips = [
        {"clip_id": f"{exercise}-{index}", "exercise": exercise}
        for exercise in ("BenchPress", "BodyWeightSquats", "Lunges", "PullUps")
        for index in (1, 2)
    ]

    selected = select_bounded_clips(clips, 5)

    assert [item["clip_id"] for item in selected] == [
        "BenchPress-1",
        "BodyWeightSquats-1",
        "Lunges-1",
        "PullUps-1",
        "BenchPress-2",
    ]


def test_dataset_export_resumes_matching_sequences(tmp_path: Path) -> None:
    import cv2

    data_root = tmp_path / "data"
    video_path = data_root / "ucf101" / "sample" / "Lunges" / "tiny.avi"
    video_path.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48)
    )
    writer.write(np.full((48, 64, 3), 80, dtype=np.uint8))
    writer.release()
    from rehab_motion.artifacts import write_json

    write_json(
        data_root / "ucf101" / "sample" / "manifest.json",
        {
            "clips": [
                {
                    "clip_id": "lunges-g01-c01",
                    "exercise": "Lunges",
                    "group": 1,
                    "clip": 1,
                    "relative_path": "ucf101/sample/Lunges/tiny.avi",
                    "sha256": sha256_file(video_path),
                },
                {
                    "clip_id": "lunges-g01-c02",
                    "exercise": "Lunges",
                    "group": 1,
                    "clip": 2,
                    "relative_path": "ucf101/sample/Lunges/tiny.avi",
                    "sha256": sha256_file(video_path),
                }
            ]
        },
    )
    calls = 0

    class StubDetector:
        def __enter__(self) -> "StubDetector":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def detect(self, rgb: np.ndarray, timestamp_ms: int) -> PoseDetection:
            nonlocal calls
            calls += 1
            values = np.full((33, 4), 0.75, dtype=np.float32)
            return PoseDetection(values, values)

    metadata = {"extractor_id": "stub-v1"}
    first = extract_pose_dataset(data_root, "sample", StubDetector, metadata, limit=1)
    second = extract_pose_dataset(data_root, "sample", StubDetector, metadata)

    assert calls == 2
    assert first["clips"] == 1
    assert first["processed"] == 1
    assert second["clips"] == 2
    assert second["processed"] == 1
    assert second["resumed"] == 1
    assert second["failures"] == 0
    assert (first["output_root"] / "pose_index.parquet").is_file()
    assert (first["output_root"] / "schema.json").is_file()
    assert (first["output_root"] / "quality_overview.png").is_file()
