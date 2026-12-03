from pathlib import Path

import numpy as np
import pandas as pd

from rehab_motion.pose import PoseDetection, write_pose_sequence
from rehab_motion.pose_overlays import draw_pose_overlay, export_pose_overlay


def test_overlay_draws_visible_landmarks_but_not_missing_pose() -> None:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    landmarks[:, 3] = 0
    landmarks[0] = [0.5, 0.5, 0.0, 0.9]

    drawn = draw_pose_overlay(frame, landmarks, minimum_visibility=0.5)
    missing = draw_pose_overlay(frame, PoseDetection.missing().landmarks)

    assert drawn[:, :, 1].max() > 0
    np.testing.assert_array_equal(missing, frame)
    assert drawn is not frame


def test_overlay_accepts_identity_colours_without_drawing_missing_points() -> None:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    landmarks = np.full((33, 4), np.nan, dtype=np.float32)
    landmarks[0] = [0.5, 0.5, 0.0, 0.9]

    drawn = draw_pose_overlay(frame, landmarks, point_color=(182, 223, 130))

    np.testing.assert_array_equal(drawn[24, 32], [182, 223, 130])


def test_exported_overlay_contains_every_source_frame(tmp_path: Path) -> None:
    import cv2

    data_root = tmp_path / "data"
    source_path = data_root / "source.avi"
    source_path.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(
        str(source_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48)
    )
    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.write(np.full((48, 64, 3), 100, dtype=np.uint8))
    writer.release()
    run_dir = data_root / "run"
    run_dir.mkdir()
    sequence_path = run_dir / "sequences" / "clip.npz"
    values = np.full((33, 4), np.nan, dtype=np.float32)
    values[:, 3] = 0
    values[0] = [0.5, 0.5, 0.0, 0.9]
    write_pose_sequence(
        sequence_path,
        [PoseDetection(values, values), PoseDetection.missing()],
        [0, 40],
        "hash",
        "stub-v1",
    )
    pd.DataFrame(
        [
            {
                "clip_id": "clip",
                "status": "processed",
                "source_path": "source.avi",
                "sequence_path": str(sequence_path.relative_to(data_root)),
                "fps": 25.0,
            }
        ]
    ).to_parquet(run_dir / "pose_index.parquet", index=False)

    output = export_pose_overlay(data_root, run_dir, "clip")

    assert output.is_file()
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    capture.release()
