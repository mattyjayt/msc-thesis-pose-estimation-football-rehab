import numpy as np
import pandas as pd

from rehab_motion.dtw import fit_transform_angle_sequences, normalized_dtw, trace_dtw_path


def test_scaler_uses_only_valid_training_observations_per_angle(tmp_path) -> None:
    rows = []
    for clip_id, split, values in (
        ("train-a", "train", [[0.0, 2.0], [2.0, 4.0]]),
        ("train-b", "train", [[4.0, 6.0], [np.nan, 8.0]]),
        ("validation-a", "validation", [[10.0, 20.0]]),
        ("test-a", "test", [[100.0, 200.0]]),
    ):
        path = tmp_path / f"{clip_id}.npz"
        array = np.asarray(values, dtype=np.float32)
        np.savez(path, angles=array, time_seconds=np.arange(len(array)) / 10)
        rows.append(
            {
                "clip_id": clip_id,
                "split": split,
                "group": {"train": 1, "validation": 2, "test": 3}[split],
                "sequence_path": path.name,
                "angles": array,
            }
        )
    index = pd.DataFrame(rows)
    result = fit_transform_angle_sequences(tmp_path, index.drop(columns="angles"), tmp_path / "out")
    assert np.allclose(result["scaler"]["mean"], [2.0, 5.0])
    assert np.allclose(result["scaler"]["scale"], [np.sqrt(8 / 3), np.sqrt(5.0)])
    with np.load(tmp_path / "out" / "sequences" / "test-a.npz") as saved:
        assert np.allclose(
            saved["angles"],
            (np.asarray([[100.0, 200.0]]) - [2.0, 5.0]) / [np.sqrt(8 / 3), np.sqrt(5.0)],
        )


def test_normalized_dtw_is_symmetric_and_identity_has_unit_similarity() -> None:
    left = np.asarray([[0.0], [0.0]], dtype=np.float32)
    right = np.asarray([[1.0], [1.0]], dtype=np.float32)
    forward = normalized_dtw(left, right, window_fraction=0.2)
    reverse = normalized_dtw(right, left, window_fraction=0.2)
    assert forward["normalized_distance"] == 1.0
    assert forward["path_length"] == 2
    assert np.isclose(forward["similarity"], np.exp(-1.0))
    assert forward == reverse
    identity = normalized_dtw(left, left, window_fraction=0.2)
    assert identity["normalized_distance"] == 0.0
    assert identity["similarity"] == 1.0


def test_trace_dtw_path_matches_distance_and_returns_monotone_frame_pairs() -> None:
    left = np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32)
    right = np.asarray([[0.0], [0.0], [1.0], [2.0]], dtype=np.float32)

    traced = trace_dtw_path(left, right, window_fraction=1.0)
    baseline = normalized_dtw(left, right, window_fraction=1.0)

    assert traced["normalized_distance"] == baseline["normalized_distance"]
    assert traced["path_length"] == baseline["path_length"]
    assert len(traced["left_indices"]) == baseline["path_length"]
    assert traced["left_indices"][0] == 0 and traced["right_indices"][0] == 0
    assert traced["left_indices"][-1] == 2 and traced["right_indices"][-1] == 3
    assert np.all(np.diff(traced["left_indices"]) >= 0)
    assert np.all(np.diff(traced["right_indices"]) >= 0)


def test_dtw_uses_only_angles_valid_in_both_matched_frames() -> None:
    left = np.asarray([[0.0, np.nan], [0.0, np.nan]], dtype=np.float32)
    right = np.asarray([[0.0, 100.0], [0.0, 100.0]], dtype=np.float32)
    result = normalized_dtw(left, right, window_fraction=0.2)
    assert result["normalized_distance"] == 0.0
    assert result["similarity"] == 1.0