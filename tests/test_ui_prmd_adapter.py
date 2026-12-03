import json
from pathlib import Path

import numpy as np
import pytest

from rehab_motion.data.ui_prmd_adapter import (
    load_ui_prmd_sequence,
    parse_repetition_description,
    prepare_ui_prmd,
)


def test_description_maps_reduced_indices_to_subjects_and_original_reps() -> None:
    description = """
e01 (deep squat) - 4 repetitions
Subject 1 (2 repetitions): 1, 2
Subject 2 (2 repetitions): 3-4
e02 (hurdle step) - 1 repetitions
Subject 1 (1 repetitions): 2
Subject 2 (0 repetitions):
"""

    assignments = parse_repetition_description(description)

    assert len(assignments) == 5
    assert assignments[0].exercise_id == "e01"
    assert assignments[0].reduced_index == 1
    assert assignments[1].subject_id == "s01"
    assert assignments[1].original_repetition == 2
    assert assignments[2].subject_id == "s02"
    assert assignments[2].original_repetition == 3
    assert assignments[3].reduced_index == 4
    assert assignments[4].exercise_id == "e02"
    assert assignments[4].original_repetition == 2


def test_sequence_loader_preserves_angles_and_native_time(tmp_path: Path) -> None:
    source = tmp_path / "e01_r1.txt"
    values = np.arange(3 * 117, dtype=np.float32).reshape(3, 117)
    np.savetxt(source, values)

    sequence = load_ui_prmd_sequence(source)

    assert sequence.values.dtype == np.float32
    assert sequence.values.shape == (3, 117)
    np.testing.assert_allclose(sequence.time_seconds, [0.0, 0.01, 0.02])


@pytest.mark.parametrize(
    "values",
    [np.zeros((2, 116), dtype=np.float32), np.full((2, 117), np.nan, dtype=np.float32)],
)
def test_sequence_loader_rejects_invalid_angle_matrices(
    tmp_path: Path, values: np.ndarray
) -> None:
    source = tmp_path / "invalid.txt"
    np.savetxt(source, values)

    with pytest.raises(ValueError, match="117 finite angle features"):
        load_ui_prmd_sequence(source)


def test_prepare_exports_subject_aware_sequences_and_integrity_report(
    tmp_path: Path,
) -> None:
    reduced_root = tmp_path / "Reduced Data"
    correct_root = reduced_root / "Correct Movements"
    incorrect_root = reduced_root / "Incorrect Movements"
    correct_root.mkdir(parents=True)
    incorrect_root.mkdir(parents=True)
    (reduced_root / "Data Description.txt").write_bytes(
        """e01 (deep – squat) - 2 repetitions
Subject 1 (1 repetitions): 1
Subject 2 (1 repetitions): 3
""".encode("cp1252"),
    )
    for reduced_index in (1, 2):
        values = np.full((3, 117), reduced_index, dtype=np.float32)
        np.savetxt(correct_root / f"e01_r{reduced_index}.txt", values)
        np.savetxt(incorrect_root / f"e01_r{reduced_index}_inc.txt", values + 10)

    index = prepare_ui_prmd(tmp_path)

    assert len(index) == 4
    assert set(index["subject_id"]) == {"s01", "s02"}
    assert set(index["label"]) == {"correct", "incorrect"}
    assert index["sequence_id"].is_unique
    first = index.iloc[0]
    assert first["source_repetition"] == 1
    assert first["frame_count"] == 3
    assert first["feature_count"] == 117
    assert not Path(first["raw_path"]).is_absolute()
    arrays = np.load(tmp_path / first["derived_path"])
    np.testing.assert_allclose(arrays["time_seconds"], [0.0, 0.01, 0.02])

    summary = json.loads((tmp_path / "derived" / "validation.json").read_text())
    assert summary["sequence_count"] == 4
    assert summary["counts"]["by_label"] == {"correct": 2, "incorrect": 2}
    assert (tmp_path / "derived" / "sequence_index.csv").is_file()
    assert (tmp_path / "derived" / "sequence_index.parquet").is_file()
    assert (tmp_path / "derived" / "overview.png").is_file()
