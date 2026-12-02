"""Simple symmetric baselines for DTW-similarity regression."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def engineered_pair_features(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compare per-angle location/spread with explicit availability indicators."""

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Pair sequences must be 2D with equal feature counts")
    if not len(a) or not len(b):
        raise ValueError("Pair sequences must be non-empty")
    features: list[float] = []
    names: list[str] = []
    for angle in range(a.shape[1]):
        left_values = a[np.isfinite(a[:, angle]), angle]
        right_values = b[np.isfinite(b[:, angle]), angle]
        available = bool(len(left_values) and len(right_values))
        if available:
            mean_distance = abs(float(left_values.mean() - right_values.mean()))
            spread_distance = abs(float(left_values.std() - right_values.std()))
        else:
            mean_distance = 0.0
            spread_distance = 0.0
        features.extend(
            [mean_distance, spread_distance, float(available), float(available)]
        )
        names.extend(
            [
                f"angle_{angle}_mean_abs_difference",
                f"angle_{angle}_std_abs_difference",
                f"angle_{angle}_mean_available",
                f"angle_{angle}_std_available",
            ]
        )
    features.extend(
        [
            abs(float(np.log(len(a) / len(b)))),
            float(min(np.isfinite(a).any(axis=1).mean(), np.isfinite(b).any(axis=1).mean())),
            abs(
                float(
                    np.isfinite(a).any(axis=1).mean()
                    - np.isfinite(b).any(axis=1).mean()
                )
            ),
        ]
    )
    names.extend(["log_length_ratio", "minimum_frame_coverage", "coverage_abs_difference"])
    return np.asarray(features, dtype=np.float64), names


def fit_training_mean(targets: np.ndarray) -> float:
    """Fit the no-feature predictor on training pairs only."""

    values = np.asarray(targets, dtype=np.float64)
    if not len(values):
        raise ValueError("Training-mean baseline requires computed training pairs")
    return float(values.mean())


def fit_ridge_regressor(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float = 1.0,
):
    """Fit standardized ridge regression on training pairs only."""

    if len(features) != len(targets) or not len(targets):
        raise ValueError("Ridge regression requires aligned non-empty features and targets")
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(features, targets)
    return model
