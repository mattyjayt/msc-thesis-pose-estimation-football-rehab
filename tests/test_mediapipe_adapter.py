from types import SimpleNamespace

import numpy as np

from rehab_motion.mediapipe_adapter import detection_from_result


def test_mediapipe_result_preserves_landmark_order_and_visibility() -> None:
    normalized = [SimpleNamespace(x=0.1, y=0.2, z=0.3, visibility=0.4)] * 33
    world = [SimpleNamespace(x=1.0, y=2.0, z=3.0, visibility=0.4)] * 33

    detection = detection_from_result(
        SimpleNamespace(pose_landmarks=[normalized], pose_world_landmarks=[world])
    )

    np.testing.assert_allclose(detection.landmarks[0], [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(detection.world_landmarks[0], [1.0, 2.0, 3.0, 0.4])


def test_empty_mediapipe_result_is_explicitly_missing() -> None:
    detection = detection_from_result(
        SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
    )

    assert np.isnan(detection.landmarks[:, :3]).all()
    np.testing.assert_array_equal(detection.landmarks[:, 3], 0)
