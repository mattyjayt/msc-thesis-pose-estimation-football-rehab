"""Leakage-safe dataset partition contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SPLITS = ("train", "validation", "test")


def assign_subject_split(
    index: pd.DataFrame,
    *,
    train_subjects: list[str],
    validation_subjects: list[str],
    test_subjects: list[str],
) -> pd.DataFrame:
    """Assign every sequence once while guaranteeing subject-disjoint partitions."""

    subject_sets = {
        "train": set(train_subjects),
        "validation": set(validation_subjects),
        "test": set(test_subjects),
    }
    if any(not subjects for subjects in subject_sets.values()):
        raise ValueError("Train, validation, and test partitions must be non-empty")
    for position, left in enumerate(SPLITS):
        for right in SPLITS[position + 1 :]:
            if subject_sets[left] & subject_sets[right]:
                raise ValueError(f"Split subjects must be disjoint: {left} overlaps {right}")

    actual_subjects = set(index["subject_id"].unique())
    assigned_subjects = set().union(*subject_sets.values())
    if actual_subjects != assigned_subjects:
        missing = sorted(actual_subjects - assigned_subjects)
        unknown = sorted(assigned_subjects - actual_subjects)
        raise ValueError(
            f"Every dataset subject must appear in exactly one partition; "
            f"missing={missing}, unknown={unknown}"
        )

    result = index.copy()
    subject_to_split = {
        subject: split for split, subjects in subject_sets.items() for subject in subjects
    }
    result["split"] = [subject_to_split[str(subject)] for subject in result["subject_id"]]
    if bool(result["split"].isna().sum()):
        raise ValueError("Every sequence must belong to exactly one partition")
    return result


def save_subject_split(
    dataset_root: Path,
    index: pd.DataFrame,
    *,
    train_subjects: list[str],
    validation_subjects: list[str],
    test_subjects: list[str],
) -> dict[str, Any]:
    """Persist split assignments, integrity summaries, and a visual audit."""

    result = assign_subject_split(
        index,
        train_subjects=train_subjects,
        validation_subjects=validation_subjects,
        test_subjects=test_subjects,
    )
    output_root = dataset_root / "derived" / "splits" / "subject_holdout_v1"
    output_root.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_root / "split_index.parquet", index=False)
    result.to_csv(output_root / "split_index.csv", index=False)

    subjects_by_split = {
        "train": train_subjects,
        "validation": validation_subjects,
        "test": test_subjects,
    }
    split_counts: dict[str, Any] = {}
    for split in SPLITS:
        subset = result.loc[result["split"] == split]
        split_counts[split] = {
            "subjects": subjects_by_split[split],
            "sequences": len(subset),
            "frames": int(subset["frame_count"].sum()),
            "labels": {
                str(label): int(count)
                for label, count in subset["label"].value_counts().sort_index().items()
            },
        }
    manifest = {
        "schema_version": 1,
        "strategy": "fixed_subject_holdout",
        "split_index": "split_index.parquet",
        "subject_overlap": False,
        "split_counts": split_counts,
    }
    (output_root / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    subject_order = sorted(result["subject_id"].unique())
    subject_counts = result.groupby("subject_id").size()
    subject_to_split = {
        subject: split for split, subjects in subjects_by_split.items() for subject in subjects
    }
    colors = {"train": "#4C78A8", "validation": "#F58518", "test": "#54A24B"}
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(
        subject_order,
        [int(subject_counts[subject]) for subject in subject_order],
        color=[colors[subject_to_split[subject]] for subject in subject_order],
    )
    axes[0].set(title="Sequences per subject", xlabel="Subject", ylabel="Sequences")
    for split in SPLITS:
        axes[0].bar([], [], color=colors[split], label=split)
    axes[0].legend()

    labels = ["correct", "incorrect"]
    width = 0.35
    positions = list(range(len(SPLITS)))
    for label_position, label in enumerate(labels):
        counts = [
            int(
                ((result["split"] == split) & (result["label"] == label)).sum()
            )
            for split in SPLITS
        ]
        offsets = [
            position + (label_position - 0.5) * width for position in positions
        ]
        axes[1].bar(offsets, counts, width=width, label=label)
    axes[1].set(
        title="Execution labels within each split",
        xlabel="Split",
        ylabel="Sequences",
        xticks=positions,
        xticklabels=SPLITS,
    )
    axes[1].legend()
    figure.suptitle("UI-PRMD · fixed subject-disjoint holdout")
    figure.tight_layout()
    figure.savefig(output_root / "split_overview.png", dpi=150)
    plt.close(figure)
    return {"output_root": output_root, "index": result, "manifest": manifest}
