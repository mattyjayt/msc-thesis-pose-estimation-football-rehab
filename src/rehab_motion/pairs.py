"""Source-group partitions precede every same-exercise pair."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

SPLITS = ("train", "validation", "test")


def assign_source_split(
    index: pd.DataFrame,
    *,
    train_groups: list[int],
    validation_groups: list[int],
    test_groups: list[int],
) -> pd.DataFrame:
    """Assign UCF source groups, never individual clips, to partitions."""

    group_sets = {
        "train": set(train_groups),
        "validation": set(validation_groups),
        "test": set(test_groups),
    }
    if any(not groups for groups in group_sets.values()):
        raise ValueError("Every source split must contain at least one group")
    for position, left in enumerate(SPLITS):
        for right in SPLITS[position + 1 :]:
            if group_sets[left] & group_sets[right]:
                raise ValueError(f"Source groups overlap: {left} and {right}")
    actual = set(index["group"].astype(int).unique())
    assigned = set().union(*group_sets.values())
    if actual != assigned:
        raise ValueError(
            f"Every source group must be assigned exactly once; "
            f"missing={sorted(actual - assigned)}, unknown={sorted(assigned - actual)}"
        )
    mapping = {
        group: split for split, groups in group_sets.items() for group in groups
    }
    result = index.copy()
    result["split"] = [mapping[int(group)] for group in result["group"]]
    return result


def build_pair_candidates(split_index: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic unordered pairs within exercise and source-disjoint split."""

    rows: list[dict[str, str | int | bool]] = []
    for (exercise, split), subset in split_index.groupby(
        ["exercise", "split"], sort=True
    ):
        clips = subset.sort_values("clip_id").to_dict(orient="records")
        for left, right in combinations(clips, 2):
            rows.append(
                {
                    "pair_id": f"{left['clip_id']}--{right['clip_id']}",
                    "exercise": exercise,
                    "split": split,
                    "clip_a": left["clip_id"],
                    "clip_b": right["clip_id"],
                    "group_a": int(left["group"]),
                    "group_b": int(right["group"]),
                    "same_group": int(left["group"]) == int(right["group"]),
                }
            )
    return pd.DataFrame(rows)
