import numpy as np

from rehab_motion.baselines import MajorityBaseline, fit_logistic_baseline


def test_majority_baseline_uses_training_prior_and_deterministic_tie() -> None:
    model = MajorityBaseline().fit(np.asarray([0, 0, 1, 1]))

    np.testing.assert_allclose(model.predict_proba(np.zeros((2, 1))), [[0.5, 0.5]] * 2)
    np.testing.assert_array_equal(model.predict(np.zeros((2, 1))), [1, 1])


def test_logistic_baseline_learns_simple_separation() -> None:
    model = fit_logistic_baseline(
        np.asarray([[0.0], [1.0], [2.0], [3.0]]),
        np.asarray([0, 0, 1, 1]),
        seed=42,
    )

    assert model.predict(np.asarray([[0.0], [3.0]])).tolist() == [0, 1]
