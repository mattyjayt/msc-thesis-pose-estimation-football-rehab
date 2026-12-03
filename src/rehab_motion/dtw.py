"""Training-only angle scaling and transparent windowed DTW."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from rehab_motion.artifacts import write_json
from rehab_motion.pairs import SPLITS, build_pair_candidates


def fit_transform_angle_sequences(
    data_root: Path,
    split_index: pd.DataFrame,
    output_root: Path,
) -> dict[str, Any]:
    """Fit complete-angle-frame statistics on train source groups only."""

    if set(split_index["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Angle scaling requires train, validation, and test source groups")
    if (split_index.groupby("group")["split"].nunique() != 1).any():
        raise ValueError("A source group cannot span scaling partitions")
    scalers: list[Any] | None = None
    fitted_frames = 0
    train = split_index.loc[split_index["split"] == "train"]
    for row in train.to_dict(orient="records"):
        with np.load(data_root / row["sequence_path"]) as saved:
            angles = np.asarray(saved["angles"], dtype=np.float32)
        if scalers is None:
            scalers = [StandardScaler() for _ in range(angles.shape[1])]
        if angles.shape[1] != len(scalers):
            raise ValueError("All angle sequences must have the same feature count")
        for feature, scaler in enumerate(scalers):
            valid = np.isfinite(angles[:, feature])
            if valid.any():
                scaler.partial_fit(angles[valid, feature].reshape(-1, 1))
        fitted_frames += int(np.isfinite(angles).any(axis=1).sum())
    if not fitted_frames or scalers is None:
        raise ValueError("No valid training angle frames are available")
    if any(not hasattr(scaler, "mean_") for scaler in scalers):
        raise ValueError("Every angle feature requires valid training observations")

    sequence_root = output_root / "sequences"
    sequence_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in split_index.to_dict(orient="records"):
        with np.load(data_root / row["sequence_path"]) as saved:
            angles = np.asarray(saved["angles"], dtype=np.float32)
            time_seconds = np.asarray(saved["time_seconds"], dtype=np.float64)
            feature_names = (
                np.asarray(saved["feature_names"])
                if "feature_names" in saved.files
                else np.asarray([f"angle_{i}" for i in range(angles.shape[1])])
            )
        transformed = np.full(angles.shape, np.nan, dtype=np.float32)
        for feature, scaler in enumerate(scalers):
            valid = np.isfinite(angles[:, feature])
            if valid.any():
                transformed[valid, feature] = scaler.transform(
                    angles[valid, feature].reshape(-1, 1)
                ).ravel()
        destination = sequence_root / f"{row['clip_id']}.npz"
        np.savez_compressed(
            destination,
            angles=transformed,
            time_seconds=time_seconds,
            feature_names=feature_names,
        )
        output_row = dict(row)
        output_row["scaled_path"] = destination.relative_to(data_root).as_posix()
        rows.append(output_row)
    scaled_index = pd.DataFrame(rows)
    scaled_index.to_parquet(output_root / "scaled_index.parquet", index=False)
    scaled_index.to_csv(output_root / "scaled_index.csv", index=False)
    metadata = {
        "schema_version": 1,
        "method": "per_angle_standard_scaler_valid_training_observations",
        "fitted_split": "train",
        "fitted_groups": sorted(int(group) for group in train["group"].unique()),
        "fitted_frames": fitted_frames,
        "feature_count": len(scalers),
        "mean": [float(scaler.mean_[0]) for scaler in scalers],
        "scale": [float(scaler.scale_[0]) for scaler in scalers],
        "variance": [float(scaler.var_[0]) for scaler in scalers],
    }
    write_json(output_root / "scaler.json", metadata)
    return {"index": scaled_index, "scaler": metadata, "output_root": output_root}


@njit(cache=True)
def _windowed_dtw_cost(
    a: np.ndarray,
    b: np.ndarray,
    a_valid: np.ndarray,
    b_valid: np.ndarray,
    window: int,
) -> tuple[float, int]:
    costs = np.full((len(a) + 1, len(b) + 1), np.inf, dtype=np.float64)
    paths = np.zeros(costs.shape, dtype=np.int64)
    costs[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        start = max(1, i - window)
        stop = min(len(b), i + window)
        for j in range(start, stop + 1):
            previous = costs[i - 1, j]
            length = paths[i - 1, j]
            if costs[i, j - 1] < previous:
                previous = costs[i, j - 1]
                length = paths[i, j - 1]
            if costs[i - 1, j - 1] < previous:
                previous = costs[i - 1, j - 1]
                length = paths[i - 1, j - 1]
            if np.isfinite(previous):
                squared = 0.0
                shared = 0
                for feature in range(a.shape[1]):
                    if a_valid[i - 1, feature] and b_valid[j - 1, feature]:
                        squared += (a[i - 1, feature] - b[j - 1, feature]) ** 2
                        shared += 1
                if shared:
                    costs[i, j] = previous + np.sqrt(squared / shared)
                    paths[i, j] = length + 1
    return costs[-1, -1], paths[-1, -1]


@njit(cache=True)
def _windowed_dtw_trace(
    a: np.ndarray,
    b: np.ndarray,
    a_valid: np.ndarray,
    b_valid: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    costs = np.full((len(a) + 1, len(b) + 1), np.inf, dtype=np.float64)
    moves = np.zeros(costs.shape, dtype=np.int8)
    costs[0, 0] = 0.0
    for i in range(1, len(a) + 1):
        start = max(1, i - window)
        stop = min(len(b), i + window)
        for j in range(start, stop + 1):
            previous = costs[i - 1, j]
            move = 1
            if costs[i, j - 1] < previous:
                previous = costs[i, j - 1]
                move = 2
            if costs[i - 1, j - 1] < previous:
                previous = costs[i - 1, j - 1]
                move = 3
            if np.isfinite(previous):
                squared = 0.0
                shared = 0
                for feature in range(a.shape[1]):
                    if a_valid[i - 1, feature] and b_valid[j - 1, feature]:
                        squared += (a[i - 1, feature] - b[j - 1, feature]) ** 2
                        shared += 1
                if shared:
                    costs[i, j] = previous + np.sqrt(squared / shared)
                    moves[i, j] = move
    left = []
    right = []
    i, j = len(a), len(b)
    while i > 0 and j > 0 and moves[i, j] > 0:
        left.append(i - 1)
        right.append(j - 1)
        move = moves[i, j]
        if move == 1:
            i -= 1
        elif move == 2:
            j -= 1
        else:
            i -= 1
            j -= 1
    left.reverse()
    right.reverse()
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def trace_dtw_path(
    left: np.ndarray, right: np.ndarray, *, window_fraction: float
) -> dict[str, Any]:
    """Return the optimal frame correspondences for the production DTW distance."""

    result = normalized_dtw(left, right, window_fraction=window_fraction)
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    window = max(abs(len(a) - len(b)), math.ceil(max(len(a), len(b)) * window_fraction))
    left_indices, right_indices = _windowed_dtw_trace(
        a, b, np.isfinite(a), np.isfinite(b), window
    )
    if len(left_indices) != result["path_length"]:
        raise RuntimeError("DTW trace does not match its calculated path length")
    return {**result, "left_indices": left_indices, "right_indices": right_indices}


def normalized_dtw(
    left: np.ndarray,
    right: np.ndarray,
    *,
    window_fraction: float,
) -> dict[str, float | int]:
    """Windowed multivariate DTW with square-root mean-square channel cost."""

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("DTW inputs must be 2D with equal feature counts")
    if not len(a) or not len(b):
        raise ValueError("DTW inputs must be non-empty")
    a_valid = np.isfinite(a)
    b_valid = np.isfinite(b)
    if not a_valid.any(axis=1).all() or not b_valid.any(axis=1).all():
        raise ValueError("Every DTW frame requires at least one finite angle")
    if not 0 <= window_fraction <= 1:
        raise ValueError("DTW window fraction must be between zero and one")
    window = max(abs(len(a) - len(b)), math.ceil(max(len(a), len(b)) * window_fraction))
    raw_cost, path_length = _windowed_dtw_cost(a, b, a_valid, b_valid, window)
    path_length = int(path_length)
    if path_length == 0:
        raise ValueError("No DTW path exists inside the configured window")
    distance = float(raw_cost / path_length)
    return {
        "normalized_distance": distance,
        "similarity": float(np.exp(-distance)),
        "path_length": path_length,
        "raw_cost": float(raw_cost),
    }


def _classification_metrics(
    pairs: pd.DataFrame, threshold: float | None
) -> dict[str, Any]:
    computed = pairs.loc[pairs["status"] == "computed"]
    result: dict[str, Any] = {
        "candidate_pairs": len(pairs),
        "computed_pairs": len(computed),
        "excluded_pairs": int((pairs["status"] != "computed").sum()),
        "same_group_pairs": int(computed["same_group"].sum()),
        "different_group_pairs": int((~computed["same_group"].astype(bool)).sum()),
        "roc_auc": None,
        "balanced_accuracy": None,
        "threshold": threshold,
    }
    if computed.empty:
        return result
    if "dtw_ms" in computed:
        result["dtw_ms_median"] = float(computed["dtw_ms"].median())
        result["dtw_ms_mean"] = float(computed["dtw_ms"].mean())
    for same_group, subset in computed.groupby("same_group"):
        label = "same_group" if same_group else "different_group"
        result[f"{label}_distance_median"] = float(
            subset["normalized_distance"].median()
        )
        result[f"{label}_similarity_median"] = float(subset["similarity"].median())
    labels = computed["same_group"].astype(int)
    if labels.nunique() == 2:
        result["roc_auc"] = float(roc_auc_score(labels, computed["similarity"]))
    if threshold is not None:
        result["balanced_accuracy"] = float(
            balanced_accuracy_score(labels, computed["similarity"] >= threshold)
        )
    return result


def _validation_threshold(validation: pd.DataFrame) -> float:
    computed = validation.loc[validation["status"] == "computed"]
    if computed.empty or computed["same_group"].nunique() < 2:
        return 0.5
    scores = np.sort(computed["similarity"].unique())
    candidates = np.unique(
        np.concatenate(([0.0], (scores[:-1] + scores[1:]) / 2, [1.0]))
    )
    labels = computed["same_group"].astype(int)
    scores_by_threshold = [
        balanced_accuracy_score(labels, computed["similarity"] >= threshold)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores_by_threshold))])


def run_dtw_baselines(
    data_root: Path,
    split_index: pd.DataFrame,
    output_root: Path,
    *,
    minimum_coverage: float = 0.5,
    minimum_frames: int = 20,
    window_fraction: float = 0.2,
    progress: Any = None,
) -> dict[str, Any]:
    """Evaluate same/different-source discrimination without learned model training."""

    output_root.mkdir(parents=True, exist_ok=True)
    scaled = fit_transform_angle_sequences(
        data_root, split_index, output_root / "scaling"
    )
    pairs = build_pair_candidates(split_index)
    rows_by_clip = scaled["index"].set_index("clip_id").to_dict(orient="index")
    sequences: dict[str, tuple[np.ndarray, int, float]] = {}
    for clip_id, row in rows_by_clip.items():
        with np.load(data_root / row["scaled_path"]) as saved:
            angles = np.asarray(saved["angles"], dtype=np.float32)
        valid = np.isfinite(angles)
        usable = valid.any(axis=1)
        sequences[str(clip_id)] = (
            angles[usable],
            int(usable.sum()),
            float(usable.mean()),
        )

    prediction_rows: list[dict[str, Any]] = []
    for position, pair in enumerate(pairs.to_dict(orient="records"), start=1):
        result = dict(pair)
        left, left_frames, left_coverage = sequences[pair["clip_a"]]
        right, right_frames, right_coverage = sequences[pair["clip_b"]]
        result.update(
            {
                "frames_a": left_frames,
                "frames_b": right_frames,
                "coverage_a": left_coverage,
                "coverage_b": right_coverage,
                "status": "computed",
                "dtw_ms": np.nan,
            }
        )
        if min(left_coverage, right_coverage) < minimum_coverage or min(
            left_frames, right_frames
        ) < minimum_frames:
            result.update(
                {
                    "status": "insufficient_quality",
                    "normalized_distance": np.nan,
                    "similarity": np.nan,
                    "path_length": 0,
                }
            )
        else:
            result["shared_angle_channels"] = int(
                (
                    np.isfinite(left).any(axis=0)
                    & np.isfinite(right).any(axis=0)
                ).sum()
            )
            started = time.perf_counter()
            try:
                result.update(
                    normalized_dtw(left, right, window_fraction=window_fraction)
                )
            except ValueError as error:
                if str(error) != "No DTW path exists inside the configured window":
                    raise
                result.update(
                    {
                        "status": "no_shared_dtw_path",
                        "normalized_distance": np.nan,
                        "similarity": np.nan,
                        "path_length": 0,
                    }
                )
            result["dtw_ms"] = 1000.0 * (time.perf_counter() - started)
        prediction_rows.append(result)
        if progress and (position % 100 == 0 or position == len(pairs)):
            progress(f"DTW {position}/{len(pairs)}")
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_parquet(output_root / "pair_predictions.parquet", index=False)
    predictions.to_csv(output_root / "pair_predictions.csv", index=False)

    threshold = _validation_threshold(
        predictions.loc[predictions["split"] == "validation"]
    )
    metrics = {}
    for split in SPLITS:
        split_pairs = predictions.loc[predictions["split"] == split]
        split_metrics = _classification_metrics(
            split_pairs, None if split == "train" else threshold
        )
        split_metrics["exercises"] = {
            str(exercise): _classification_metrics(
                subset, None if split == "train" else threshold
            )
            for exercise, subset in split_pairs.groupby("exercise", sort=True)
        }
        metrics[split] = split_metrics
    write_json(output_root / "metrics.json", metrics)
    configuration = {
        "method": "windowed_multivariate_dtw",
        "window_fraction": window_fraction,
        "distance": "raw_cost_divided_by_path_length",
        "channel_cost": "root_mean_squared_standardized_angle_difference",
        "similarity": "exp(-normalized_distance)",
        "minimum_valid_angle_coverage": minimum_coverage,
        "minimum_valid_angle_frames": minimum_frames,
        "missing_policy": "per_angle_validity_shared_channels_only_no_interpolation",
        "threshold_selected_on": "validation_only",
        "selected_threshold": threshold,
        "target_meaning": "same_source_group_sanity_check_not_clinical_correctness",
        "scaler": scaled["scaler"],
    }
    write_json(output_root / "configuration.json", configuration)

    computed = predictions.loc[predictions["status"] == "computed"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for axis, split in zip(axes, SPLITS, strict=True):
        subset = computed.loc[computed["split"] == split]
        values = [
            subset.loc[subset["same_group"] == label, "normalized_distance"].tolist()
            for label in (True, False)
        ]
        if any(values):
            axis.boxplot(values, tick_labels=["Same group", "Different group"])
        axis.set(title=split.capitalize(), xlabel="Pair type")
    axes[0].set_ylabel("Path-normalized DTW distance")
    figure.suptitle("Transparent DTW source-group sanity baseline")
    figure.tight_layout()
    figure.savefig(output_root / "dtw_overview.png", dpi=150)
    plt.close(figure)
    return {
        "output_root": output_root,
        "predictions": predictions,
        "metrics": metrics,
        "configuration": configuration,
    }
