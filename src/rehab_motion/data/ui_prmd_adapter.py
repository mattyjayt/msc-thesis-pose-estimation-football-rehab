"""Canonical UI-PRMD sequence metadata and array adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rehab_motion.artifacts import write_json

VICON_SAMPLING_RATE_HZ = 100.0
ANGLE_FEATURE_COUNT = 117


@dataclass(frozen=True)
class SequenceArrays:
    """A variable-length angle matrix and its native Vicon time axis."""

    values: np.ndarray
    time_seconds: np.ndarray


@dataclass(frozen=True)
class RepetitionAssignment:
    """Map one reduced dataset file index back to its source subject/repetition."""

    exercise_id: str
    reduced_index: int
    subject_id: str
    original_repetition: int


def _expand_repetitions(value: str) -> list[int]:
    repetitions: list[int] = []
    for token in (part.strip() for part in value.split(",")):
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", maxsplit=1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"Descending repetition range: {token}")
            repetitions.extend(range(start, end + 1))
        else:
            repetitions.append(int(token))
    return repetitions


def parse_repetition_description(description: str) -> list[RepetitionAssignment]:
    """Parse the dataset's documented per-exercise subject/repetition mapping."""

    assignments: list[RepetitionAssignment] = []
    current_exercise: str | None = None
    current_reduced_index = 0
    expected_count = 0

    def validate_exercise_count() -> None:
        if current_exercise is not None and current_reduced_index != expected_count:
            raise ValueError(
                f"{current_exercise} documents {expected_count} repetitions, "
                f"but maps {current_reduced_index}"
            )

    for raw_line in description.splitlines():
        line = raw_line.strip()
        exercise_match = re.match(r"^e(\d{2})\s+\([^)]*\)\s+-\s+(\d+)\s+repetitions$", line)
        if exercise_match:
            validate_exercise_count()
            current_exercise = f"e{exercise_match.group(1)}"
            expected_count = int(exercise_match.group(2))
            current_reduced_index = 0
            continue
        subject_match = re.match(r"^Subject\s+(\d+)\s+\((\d+)\s+repetitions\):\s*(.*)$", line)
        if not subject_match:
            continue
        if current_exercise is None:
            raise ValueError("Subject mapping encountered before an exercise heading")
        subject_id = f"s{int(subject_match.group(1)):02d}"
        declared_count = int(subject_match.group(2))
        repetitions = _expand_repetitions(subject_match.group(3))
        if len(repetitions) != declared_count:
            raise ValueError(
                f"{current_exercise}/{subject_id} declares {declared_count} repetitions, "
                f"but lists {len(repetitions)}"
            )
        for repetition in repetitions:
            current_reduced_index += 1
            assignments.append(
                RepetitionAssignment(
                    exercise_id=current_exercise,
                    reduced_index=current_reduced_index,
                    subject_id=subject_id,
                    original_repetition=repetition,
                )
            )

    validate_exercise_count()
    return assignments


def load_ui_prmd_sequence(path: Path) -> SequenceArrays:
    """Load 39 three-dimensional Vicon joint angles without resampling them."""

    values = np.loadtxt(path, dtype=np.float32, ndmin=2)
    if (
        values.shape[0] == 0
        or values.shape[1] != ANGLE_FEATURE_COUNT
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{path} must contain 117 finite angle features per frame")
    time_seconds = np.arange(values.shape[0], dtype=np.float64) / VICON_SAMPLING_RATE_HZ
    return SequenceArrays(values=values, time_seconds=time_seconds)


def _write_integrity_overview(index: pd.DataFrame, destination: Path) -> None:
    """Render the dataset-level checks without requiring a notebook or display server."""

    figure = Figure(figsize=(12, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    colors = {"correct": "#2a6f97", "incorrect": "#e07a5f"}

    subject_counts = index.groupby(["subject_id", "label"]).size().unstack(fill_value=0)
    bottom = np.zeros(len(subject_counts))
    for label in ("correct", "incorrect"):
        values = np.asarray(subject_counts[label])
        axes[0, 0].bar(
            subject_counts.index, values, bottom=bottom, label=label, color=colors[label]
        )
        bottom += values
    axes[0, 0].set(title="Sequences by subject", xlabel="Subject", ylabel="Sequences")
    axes[0, 0].legend(frameon=False)

    exercise_counts = index.groupby(["exercise_id", "label"]).size().unstack(fill_value=0)
    bottom = np.zeros(len(exercise_counts))
    for label in ("correct", "incorrect"):
        values = np.asarray(exercise_counts[label])
        axes[0, 1].bar(
            exercise_counts.index, values, bottom=bottom, label=label, color=colors[label]
        )
        bottom += values
    axes[0, 1].set(title="Sequences by exercise", xlabel="Exercise", ylabel="Sequences")

    axes[1, 0].hist(index["frame_count"], bins=25, color="#6a994e", edgecolor="white")
    axes[1, 0].set(
        title="Native sequence lengths",
        xlabel=f"Frames at {VICON_SAMPLING_RATE_HZ:.0f} Hz",
        ylabel="Sequences",
    )

    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.02,
        0.96,
        "Canonical export checks\n\n"
        f"Sequences: {len(index):,}\n"
        f"Subjects: {index['subject_id'].nunique()}\n"
        f"Exercises: {index['exercise_id'].nunique()}\n"
        f"Angle features: {index['feature_count'].iloc[0]}\n"
        f"Total frames: {index['frame_count'].sum():,}\n"
        f"Median duration: {index['duration_seconds'].median():.2f} s\n"
        "Values finite: yes\n"
        "Resampling: none",
        va="top",
        fontsize=12,
        linespacing=1.5,
    )
    figure.suptitle("UI-PRMD reduced — canonical data integrity", fontsize=16)
    figure.savefig(destination, dpi=150)
    figure.clear()


def prepare_ui_prmd(dataset_root: Path) -> pd.DataFrame:
    """Export compressed canonical arrays, a sequence index, and integrity summaries."""

    reduced_root = dataset_root / "Reduced Data"
    description_path = reduced_root / "Data Description.txt"
    assignments = parse_repetition_description(description_path.read_text(encoding="cp1252"))
    derived_root = dataset_root / "derived"
    records: list[dict[str, object]] = []

    for assignment in assignments:
        for label, target, directory in (
            ("correct", 1, "Correct Movements"),
            ("incorrect", 0, "Incorrect Movements"),
        ):
            incorrect_suffix = "_inc" if target == 0 else ""
            filename = (
                f"{assignment.exercise_id}_r{assignment.reduced_index}{incorrect_suffix}.txt"
            )
            raw_path = reduced_root / directory / filename
            sequence = load_ui_prmd_sequence(raw_path)
            sequence_id = (
                f"ui-prmd-{assignment.exercise_id}-{assignment.subject_id}-"
                f"{label}-r{assignment.reduced_index:03d}"
            )
            derived_path = (
                derived_root
                / "sequences"
                / assignment.exercise_id
                / label
                / f"{sequence_id}.npz"
            )
            derived_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                derived_path,
                values=sequence.values,
                time_seconds=sequence.time_seconds,
                sampling_rate_hz=np.array(VICON_SAMPLING_RATE_HZ),
                schema_version=np.array(1, dtype=np.int64),
            )
            records.append(
                {
                    "sequence_id": sequence_id,
                    "subject_id": assignment.subject_id,
                    "exercise_id": assignment.exercise_id,
                    "source_repetition": assignment.original_repetition,
                    "reduced_index": assignment.reduced_index,
                    "label": label,
                    "target": target,
                    "frame_count": sequence.values.shape[0],
                    "feature_count": sequence.values.shape[1],
                    "duration_seconds": sequence.values.shape[0] / VICON_SAMPLING_RATE_HZ,
                    "sampling_rate_hz": VICON_SAMPLING_RATE_HZ,
                    "raw_path": raw_path.relative_to(dataset_root).as_posix(),
                    "derived_path": derived_path.relative_to(dataset_root).as_posix(),
                }
            )

    index = pd.DataFrame.from_records(records)
    if index.empty or not index["sequence_id"].is_unique:
        raise ValueError("UI-PRMD adapter produced an empty or non-unique sequence index")
    index.to_csv(derived_root / "sequence_index.csv", index=False)
    index.to_parquet(derived_root / "sequence_index.parquet", index=False)
    summary = {
        "schema_version": 1,
        "dataset": "ui_prmd_reduced",
        "sequence_count": len(index),
        "feature_representation": "39 Vicon joints × 3 angles, source column order preserved",
        "sampling_rate_hz": VICON_SAMPLING_RATE_HZ,
        "counts": {
            "by_label": {key: int(value) for key, value in index["label"].value_counts().items()},
            "by_subject": {
                key: int(value)
                for key, value in index["subject_id"].value_counts().sort_index().items()
            },
            "by_exercise": {
                key: int(value)
                for key, value in index["exercise_id"].value_counts().sort_index().items()
            },
        },
        "frames": {
            "total": int(index["frame_count"].sum()),
            "minimum": int(index["frame_count"].min()),
            "median": float(index["frame_count"].median()),
            "maximum": int(index["frame_count"].max()),
        },
        "all_values_finite": True,
    }
    write_json(derived_root / "validation.json", summary)
    write_json(
        derived_root / "schema.json",
        {
            "schema_version": 1,
            "arrays": {
                "values": "float32 [frames, 117]",
                "time_seconds": "float64 [frames], reconstructed at the documented 100 Hz",
            },
            "feature_names": [f"angle_{index:03d}" for index in range(ANGLE_FEATURE_COUNT)],
            "feature_order_note": (
                "Generic names deliberately preserve source column order; anatomical joint names "
                "must not be assigned without a verified dataset mapping."
            ),
        },
    )
    _write_integrity_overview(index, derived_root / "overview.png")
    return index
