"""Deterministic sequence-level features for non-neural baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rehab_motion.artifacts import write_json

TEMPORAL_STATISTICS = (
    "mean",
    "std",
    "min",
    "max",
    "median",
    "q25",
    "q75",
    "first",
    "last",
    "mean_abs_delta",
    "delta_std",
    "slope",
)


def extract_sequence_features(
    values: np.ndarray, time_seconds: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Summarize each channel without resampling or using another sequence."""

    values = np.asarray(values, dtype=np.float64)
    time_seconds = np.asarray(time_seconds, dtype=np.float64)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("Feature extraction requires a non-empty [frames, channels] matrix")
    if time_seconds.shape != (len(values),) or not np.isfinite(time_seconds).all():
        raise ValueError("Time must be a finite vector matching the sequence frames")
    if len(values) > 1 and not (np.diff(time_seconds) > 0).all():
        raise ValueError("Sequence time must be strictly increasing")
    if not np.isfinite(values).all():
        raise ValueError("Feature extraction requires finite sequence values")

    deltas = np.diff(values, axis=0)
    centered_time = time_seconds - time_seconds.mean()
    denominator = float(np.square(centered_time).sum())
    slope = (
        (centered_time[:, None] * values).sum(axis=0) / denominator
        if denominator > 0
        else np.zeros(values.shape[1], dtype=np.float64)
    )
    statistics = (
        values.mean(axis=0),
        values.std(axis=0),
        values.min(axis=0),
        values.max(axis=0),
        np.median(values, axis=0),
        np.quantile(values, 0.25, axis=0),
        np.quantile(values, 0.75, axis=0),
        values[0],
        values[-1],
        np.abs(deltas).mean(axis=0) if len(deltas) else np.zeros(values.shape[1]),
        deltas.std(axis=0) if len(deltas) else np.zeros(values.shape[1]),
        slope,
    )
    names = [
        f"angle_{channel:03d}__{statistic}"
        for statistic in TEMPORAL_STATISTICS
        for channel in range(values.shape[1])
    ]
    features = np.concatenate([*statistics, np.asarray([time_seconds[-1] - time_seconds[0]])])
    return features.astype(np.float32), [*names, "duration_seconds"]


def build_ui_prmd_features(dataset_root: Path) -> dict[str, Any]:
    """Build one fixed-length feature vector per preprocessed canonical sequence."""

    preprocessed_root = dataset_root / "derived" / "preprocessed" / "standard"
    metadata = pd.read_parquet(preprocessed_root / "sequence_index.parquet")
    exercises = sorted(metadata["exercise_id"].unique())
    feature_rows: list[np.ndarray] = []
    feature_names: list[str] | None = None
    for row in metadata.to_dict(orient="records"):
        with np.load(dataset_root / row["derived_path"]) as arrays:
            features, names = extract_sequence_features(
                arrays["values"], arrays["time_seconds"]
            )
        one_hot = np.asarray(
            [float(row["exercise_id"] == exercise) for exercise in exercises],
            dtype=np.float32,
        )
        feature_rows.append(np.concatenate([features, one_hot]))
        current_names = [*names, *[f"exercise__{exercise}" for exercise in exercises]]
        if feature_names is None:
            feature_names = current_names
        elif current_names != feature_names:
            raise ValueError("Feature schema changed between sequences")

    matrix = np.stack(feature_rows).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains non-finite values")
    output_root = dataset_root / "derived" / "features" / "statistical_v1"
    output_root.mkdir(parents=True, exist_ok=True)
    metadata.to_parquet(output_root / "index.parquet", index=False)
    metadata.to_csv(output_root / "index.csv", index=False)
    np.savez_compressed(
        output_root / "features.npz",
        values=matrix,
        sequence_ids=metadata["sequence_id"].to_numpy(dtype=str),
    )
    write_json(output_root / "feature_names.json", {"names": feature_names or []})
    validation = {
        "sequences": len(metadata),
        "feature_count": matrix.shape[1],
        "finite": True,
        "exercises": exercises,
        "exercise_one_hot": True,
        "resampling_applied": False,
    }
    write_json(output_root / "validation.json", validation)
    return {
        "output_root": output_root,
        "metadata": metadata,
        "matrix": matrix,
        "feature_names": feature_names or [],
        "validation": validation,
    }
