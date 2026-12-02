import pandas as pd

from rehab_motion.pairs import assign_source_split, build_pair_candidates


def _clips() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"clip_id": f"squat-g{group}-c{clip}", "exercise": "Squat", "group": group}
            for group in (1, 2, 3, 4)
            for clip in (1, 2)
        ]
    )


def test_source_groups_are_assigned_to_exactly_one_partition() -> None:
    result = assign_source_split(
        _clips(), train_groups=[1, 2], validation_groups=[3], test_groups=[4]
    )
    assert result.groupby("group")["split"].nunique().eq(1).all()
    grouped = result.groupby("split")["group"].unique()
    assert {key: value.tolist() for key, value in grouped.items()} == {
        "test": [4],
        "train": [1, 2],
        "validation": [3],
    }


def test_pairs_stay_within_exercise_split_and_label_same_group_only() -> None:
    split = assign_source_split(
        _clips(), train_groups=[1, 2], validation_groups=[3], test_groups=[4]
    )
    pairs = build_pair_candidates(split)
    train = pairs.loc[pairs["split"] == "train"]
    assert len(pairs) == 8
    assert len(train) == 6
    assert train["same_group"].sum() == 2
    assert not train["same_group"].sum() == len(train)
    for row in pairs.itertuples():
        assert row.clip_a < row.clip_b
        assert row.exercise == "Squat"
        assert row.group_a == row.group_b if row.same_group else row.group_a != row.group_b
