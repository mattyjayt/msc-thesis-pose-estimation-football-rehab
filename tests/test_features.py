import numpy as np

from rehab_motion.features import extract_sequence_features


def test_sequence_features_capture_level_and_temporal_change() -> None:
    values = np.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    time_seconds = np.asarray([0.0, 0.01])

    features, names = extract_sequence_features(values, time_seconds)
    by_name = dict(zip(names, features, strict=True))

    assert by_name["angle_000__mean"] == 1.0
    assert by_name["angle_001__mean"] == 2.0
    assert by_name["angle_000__first"] == 0.0
    assert by_name["angle_001__last"] == 3.0
    assert by_name["angle_000__mean_abs_delta"] == 2.0
    assert by_name["angle_001__slope"] == 200.0
    assert by_name["duration_seconds"] == 0.01
    assert len(features) == 2 * 12 + 1


def test_single_frame_sequence_has_safe_temporal_features() -> None:
    features, names = extract_sequence_features(
        np.asarray([[4.0]], dtype=np.float32), np.asarray([0.0])
    )
    by_name = dict(zip(names, features, strict=True))

    assert by_name["angle_000__mean_abs_delta"] == 0.0
    assert by_name["angle_000__delta_std"] == 0.0
    assert by_name["angle_000__slope"] == 0.0
