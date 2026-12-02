import numpy as np
import pytest

from rehab_motion.similarity_baselines import (
    engineered_pair_features,
    fit_ridge_regressor,
    fit_training_mean,
)
from rehab_motion.similarity_evaluation import regression_metrics


def test_engineered_pair_features_are_symmetric_and_mark_missing_channels() -> None:
    left = np.asarray([[0.0, 1.0], [2.0, np.nan], [4.0, 3.0]])
    right = np.asarray([[2.0, np.nan], [2.0, np.nan]])
    forward, names = engineered_pair_features(left, right)
    reverse, _ = engineered_pair_features(right, left)
    assert np.isfinite(forward).all()
    assert np.allclose(forward, reverse)
    assert len(forward) == len(names)
    assert forward[-3] == pytest.approx(abs(np.log(3 / 2)))
    assert forward[-2] == pytest.approx(1.0)
    assert forward[-1] == pytest.approx(0.0)
    assert forward[6] == 0.0  # angle 1 mean-distance availability
    assert forward[7] == 0.0  # angle 1 spread-distance availability


def test_training_mean_and_ridge_are_fit_only_on_supplied_training_pairs() -> None:
    targets = np.asarray([0.2, 0.4, 0.8])
    assert fit_training_mean(targets) == pytest.approx(0.4666666667)
    features = np.asarray([[0.0], [1.0], [2.0]])
    model = fit_ridge_regressor(features, targets, alpha=1.0)
    prediction = model.predict(np.asarray([[3.0]]))
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_regression_metrics_cover_error_ranking_and_calibration() -> None:
    result = regression_metrics(
        np.asarray([0.0, 0.5, 1.0]),
        np.asarray([0.1, 0.4, 0.9]),
    )
    assert result["support"] == 3
    assert result["mae"] == pytest.approx(0.1)
    assert result["rmse"] == pytest.approx(0.1)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["calibration_ece"] >= 0
