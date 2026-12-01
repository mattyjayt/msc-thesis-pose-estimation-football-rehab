"""Simple, deterministic reference models for movement execution correctness."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MajorityBaseline:
    """Predict the training majority class and expose the training class prior."""

    def __init__(self) -> None:
        self.positive_prior = 0.0

    def fit(self, targets: np.ndarray) -> MajorityBaseline:
        self.positive_prior = float(np.asarray(targets, dtype=np.float64).mean())
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        positive = np.full(len(features), self.positive_prior, dtype=np.float64)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(len(features), int(self.positive_prior >= 0.5), dtype=np.int64)


def fit_logistic_baseline(
    features: np.ndarray, targets: np.ndarray, *, seed: int
):
    """Fit all feature scaling and logistic parameters on training rows only."""

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
            solver="liblinear",
        ),
    )
    return model.fit(features, targets)
