"""Training-only preprocessing for variable-length canonical sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from rehab_motion.data.splits import SPLITS


def _output_sequence_path(row: dict[str, Any], output_root: Path) -> Path:
    source_path = Path(row["derived_path"])
    try:
        relative_path = source_path.relative_to("derived")
    except ValueError:
        relative_path = Path("sequences") / source_path.name
    return output_root / relative_path


def fit_standardize_sequences(
    dataset_root: Path,
    split_index: pd.DataFrame,
) -> dict[str, Any]:
    """Fit frame statistics on train subjects and apply them unchanged to every split."""

    if split_index["sequence_id"].duplicated().any():
        raise ValueError("Sequence IDs must be unique before preprocessing")
    if set(split_index["split"].unique()) != set(SPLITS):
        raise ValueError("Preprocessing requires train, validation, and test partitions")
    if (split_index.groupby("subject_id")["split"].nunique() != 1).any():
        raise ValueError("A subject cannot appear in multiple preprocessing partitions")

    train_rows = split_index.loc[split_index["split"] == "train"]
    scaler: Any = StandardScaler()
    fitted_frames = 0
    for row in train_rows.to_dict(orient="records"):
        with np.load(dataset_root / row["derived_path"]) as arrays:
            values = np.asarray(arrays["values"], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite training values in {row['sequence_id']}")
        scaler.partial_fit(values)
        fitted_frames += len(values)

    output_root = dataset_root / "derived" / "preprocessed" / "standard"
    (output_root / "sequences").mkdir(parents=True, exist_ok=True)
    transformed_rows: list[dict[str, Any]] = []
    train_sum = np.zeros(scaler.n_features_in_, dtype=np.float64)
    train_squared_sum = np.zeros(scaler.n_features_in_, dtype=np.float64)
    for row in split_index.to_dict(orient="records"):
        with np.load(dataset_root / row["derived_path"]) as arrays:
            values = np.asarray(arrays["values"], dtype=np.float32)
            time_seconds = np.asarray(arrays["time_seconds"], dtype=np.float64)
            sampling_rate_hz = float(arrays["sampling_rate_hz"])
            schema_version = int(arrays["schema_version"])
        transformed = np.asarray(scaler.transform(values), dtype=np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError(f"Scaling produced non-finite values for {row['sequence_id']}")
        if row["split"] == "train":
            train_sum += transformed.sum(axis=0, dtype=np.float64)
            train_squared_sum += np.square(transformed).sum(axis=0, dtype=np.float64)

        output_path = _output_sequence_path(row, output_root)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            values=transformed,
            time_seconds=time_seconds,
            sampling_rate_hz=np.float64(sampling_rate_hz),
            schema_version=np.int64(schema_version),
        )
        transformed_row = dict(row)
        transformed_row["derived_path"] = output_path.relative_to(dataset_root).as_posix()
        transformed_rows.append(transformed_row)

    output_index = pd.DataFrame(transformed_rows)
    output_index.to_parquet(output_root / "sequence_index.parquet", index=False)
    output_index.to_csv(output_root / "sequence_index.csv", index=False)
    scaler_metadata = {
        "schema_version": 1,
        "method": "standard_scaler",
        "fitted_split": "train",
        "fitted_subjects": sorted(train_rows["subject_id"].unique().tolist()),
        "fitted_frames": fitted_frames,
        "feature_count": int(scaler.n_features_in_),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "variance": scaler.var_.tolist(),
    }
    (output_root / "scaler.json").write_text(
        json.dumps(scaler_metadata, indent=2), encoding="utf-8"
    )
    train_mean = train_sum / fitted_frames
    train_variance = np.maximum(
        train_squared_sum / fitted_frames - np.square(train_mean), 0.0
    )
    validation = {
        "fitted_split": "train",
        "fitted_subjects": scaler_metadata["fitted_subjects"],
        "fitted_frames": fitted_frames,
        "split_sequence_counts": {
            split: int((output_index["split"] == split).sum()) for split in SPLITS
        },
        "train_max_absolute_scaled_mean": float(np.abs(train_mean).max()),
        "train_scaled_standard_deviation_range": [
            float(np.sqrt(train_variance).min()),
            float(np.sqrt(train_variance).max()),
        ],
        "finite_outputs": True,
        "native_time_preserved": True,
        "resampling_applied": False,
    }
    (output_root / "validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )
    return {
        "output_root": output_root,
        "index": output_index,
        "scaler": scaler_metadata,
        "validation": validation,
    }
