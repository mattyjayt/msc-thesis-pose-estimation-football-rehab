import pandas as pd
import pytest

from rehab_motion.data.splits import assign_subject_split


def test_subject_split_is_complete_and_disjoint() -> None:
    index = pd.DataFrame(
        {
            "sequence_id": ["a", "b", "c", "d"],
            "subject_id": ["s01", "s01", "s02", "s03"],
        }
    )

    result = assign_subject_split(
        index,
        train_subjects=["s01"],
        validation_subjects=["s02"],
        test_subjects=["s03"],
    )

    assert result["split"].tolist() == ["train", "train", "validation", "test"]
    assert set(result.loc[result["split"] == "train", "subject_id"]) == {"s01"}


def test_subject_split_rejects_overlap() -> None:
    index = pd.DataFrame({"sequence_id": ["a", "b"], "subject_id": ["s01", "s02"]})

    with pytest.raises(ValueError, match="disjoint"):
        assign_subject_split(
            index,
            train_subjects=["s01"],
            validation_subjects=["s01"],
            test_subjects=["s02"],
        )


def test_subject_split_rejects_missing_subject() -> None:
    index = pd.DataFrame({"sequence_id": ["a"], "subject_id": ["s01"]})

    with pytest.raises(ValueError, match="exactly one partition"):
        assign_subject_split(
            index,
            train_subjects=["s02"],
            validation_subjects=["s03"],
            test_subjects=["s04"],
        )
