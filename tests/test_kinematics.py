import numpy as np
import pandas as pd

from rehab_motion.kinematics import compute_kinematics, save_kinematics_overview


def test_computes_pixel_corrected_joint_angles_and_native_velocity() -> None:
    landmarks = np.full((2, 33, 4), np.nan, dtype=np.float32)
    landmarks[:, :, 3] = 1.0
    # Left elbow (13), shoulder-elbow-wrist: 90 degrees after aspect correction.
    landmarks[:, 11, :2] = [0.0, 1.0]
    landmarks[:, 13, :2] = [0.0, 0.0]
    landmarks[:, 15, :2] = [0.25, 0.0]
    angles, velocity, valid = compute_kinematics(
        landmarks, width=100, height=200, time_seconds=np.asarray([0.0, 0.5])
    )
    names = valid["feature_names"]
    elbow = names.index("left_elbow_angle_deg")
    assert np.allclose(angles[:, elbow], 90.0)
    assert np.allclose(velocity[0, elbow], 0.0)
    assert np.isnan(velocity[1, elbow])


def test_low_visibility_landmark_invalidates_only_dependent_angles() -> None:
    landmarks = np.zeros((1, 33, 4), dtype=np.float32)
    landmarks[:, :, 3] = 1.0
    landmarks[0, 13, 3] = 0.2
    landmarks[0, 12, :2] = [0.0, 1.0]
    landmarks[0, 14, :2] = [1.0, 0.0]
    angles, velocity, valid = compute_kinematics(
        landmarks, width=100, height=100, time_seconds=np.asarray([0.0])
    )
    elbow = valid["feature_names"].index("left_elbow_angle_deg")
    shoulder = valid["feature_names"].index("right_shoulder_angle_deg")
    assert np.isnan(angles[0, elbow])
    assert np.isnan(velocity[0, elbow])
    assert not valid["angle_valid"][0, elbow]
    assert np.isfinite(angles[0, shoulder])


def test_kinematics_overview_uses_saved_arrays(tmp_path) -> None:
    np.savez(
        tmp_path / "squat.npz",
        angles=np.asarray([[90.0] * 10, [80.0] * 10], dtype=np.float32),
        angle_valid=np.ones((2, 10), dtype=bool),
        time_seconds=np.asarray([0.0, 0.04]),
    )
    index = pd.DataFrame(
        {
            "clip_id": ["squat"],
            "valid_angle_coverage": [1.0],
            "sequence_path": ["squat.npz"],
        }
    )
    output = save_kinematics_overview(tmp_path, index, tmp_path / "overview.png")
    assert output.exists()
    assert output.stat().st_size > 0
