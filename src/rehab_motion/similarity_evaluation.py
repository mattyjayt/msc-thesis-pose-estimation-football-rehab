"""Shared regression, ranking, calibration, and failure-analysis contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def calibration_bins(
    targets: np.ndarray,
    predictions: np.ndarray,
    *,
    bin_count: int = 10,
) -> list[dict[str, float | int]]:
    """Equal-width predicted-similarity bins with observed/predicted means."""

    target = np.asarray(targets, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    rows: list[dict[str, float | int]] = []
    for index in range(bin_count):
        lower = index / bin_count
        upper = (index + 1) / bin_count
        selected = (predicted >= lower) & (
            predicted <= upper if index == bin_count - 1 else predicted < upper
        )
        if selected.any():
            rows.append(
                {
                    "bin": index,
                    "lower": lower,
                    "upper": upper,
                    "support": int(selected.sum()),
                    "predicted_mean": float(predicted[selected].mean()),
                    "target_mean": float(target[selected].mean()),
                    "absolute_calibration_gap": abs(
                        float(predicted[selected].mean() - target[selected].mean())
                    ),
                }
            )
    return rows


def regression_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute error, monotonic ranking, and equal-width calibration error."""

    target = np.asarray(targets, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if target.shape != predicted.shape or target.ndim != 1:
        raise ValueError("Regression targets and predictions must be aligned vectors")
    if not len(target):
        return {
            "support": 0,
            "mae": None,
            "rmse": None,
            "spearman": None,
            "calibration_ece": None,
        }
    errors = predicted - target
    correlation = (
        float(spearmanr(target, predicted).statistic)
        if len(np.unique(target)) > 1 and len(np.unique(predicted)) > 1
        else None
    )
    bins = calibration_bins(target, predicted)
    calibration_ece = (
        sum(row["support"] * row["absolute_calibration_gap"] for row in bins) / len(target)
        if bins
        else None
    )
    return {
        "support": len(target),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(errors.mean()),
        "spearman": correlation,
        "calibration_ece": float(calibration_ece) if calibration_ece is not None else None,
    }


def failure_strata(predictions: pd.DataFrame) -> pd.DataFrame:
    """Evaluate identical predictions by exercise, quality, and duration mismatch."""

    computed = predictions.loc[predictions["status"] == "computed"].copy()
    computed["minimum_coverage_bin"] = pd.cut(
        computed[["coverage_a", "coverage_b"]].min(axis=1),
        bins=[-np.inf, 0.5, 0.8, 0.95, np.inf],
        labels=["<=0.50", "0.50-0.80", "0.80-0.95", ">0.95"],
        include_lowest=True,
    )
    length_ratio = np.maximum(computed["frames_a"], computed["frames_b"]) / np.minimum(
        computed["frames_a"], computed["frames_b"]
    )
    computed["length_ratio_bin"] = pd.cut(
        length_ratio,
        bins=[-np.inf, 1.25, 2.0, np.inf],
        labels=["<=1.25", "1.25-2.0", ">2.0"],
        include_lowest=True,
    )
    rows = []
    for model, model_frame in computed.groupby("model", sort=True):
        for split, split_frame in model_frame.groupby("split", sort=True):
            for stratum in ["exercise", "minimum_coverage_bin", "length_ratio_bin"]:
                for group, subset in split_frame.groupby(stratum, observed=True, sort=True):
                    rows.append(
                        {
                            "model": model,
                            "split": split,
                            "stratum": stratum,
                            "group": str(group),
                            **regression_metrics(
                                subset["target_similarity"].to_numpy(),
                                subset["predicted_similarity"].to_numpy(),
                            ),
                        }
                    )
    return pd.DataFrame(rows)
