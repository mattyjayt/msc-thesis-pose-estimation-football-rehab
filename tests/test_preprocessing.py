from pathlib import Path

import numpy as np
import pandas as pd

from rehab_motion.data.preprocessing import fit_standardize_sequences


def _write_sequence(root: Path, sequence_id: str, values: list[list[float]]) -> str:
    path = root / f"{sequence_id}.npz"
    values_array = np.asarray(values, dtype=np.float32)
    np.savez_compressed(
        path,
        values=values_array,
        time_seconds=np.arange(len(values_array), dtype=np.float64) / 100.0,
        sampling_rate_hz=np.float64(100.0),
        schema_version=np.int64(1),
    )
    return path.name


def test_scaler_is_fitted_on_training_subjects_only(tmp_path: Path) -> None:
    rows = []
    for sequence_id, subject, split, values in [
        ("train", "s01", "train", [[0, 10], [2, 14]]),
        ("validation", "s02", "validation", [[100, 110]]),
        ("test", "s03", "test", [[200, 210]]),
    ]:
        path = _write_sequence(tmp_path, sequence_id, values)
        rows.append(
            {
                "sequence_id": sequence_id,
                "subject_id": subject,
                "split": split,
                "derived_path": path,
                "frame_count": len(values),
                "feature_count": 2,
            }
        )

    result = fit_standardize_sequences(tmp_path, pd.DataFrame(rows))

    np.testing.assert_allclose(result["scaler"]["mean"], [1.0, 12.0])
    np.testing.assert_allclose(result["scaler"]["scale"], [1.0, 2.0])
    assert result["scaler"]["fitted_frames"] == 2
    assert result["scaler"]["fitted_subjects"] == ["s01"]

    output_root = result["output_root"]
    output_index = pd.read_parquet(output_root / "sequence_index.parquet")
    cases = [
        ("train", [[-1.0, -1.0], [1.0, 1.0]]),
        ("validation", [[99.0, 49.0]]),
        ("test", [[199.0, 99.0]]),
    ]
    for split, expected in cases:
        row = output_index.loc[output_index["split"] == split].iloc[0]
        with np.load(tmp_path / row["derived_path"]) as arrays:
            np.testing.assert_allclose(arrays["values"], expected)
            np.testing.assert_allclose(
                arrays["time_seconds"],
                np.arange(len(expected), dtype=np.float64) / 100.0,
            )
