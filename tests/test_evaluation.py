from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rehab_motion.evaluation import binary_classification_metrics, evaluate_run


def test_binary_metrics_include_confusion_counts_and_errors() -> None:
    metrics = binary_classification_metrics(
        np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.2, 0.4, 0.8])
    )

    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx(0.7333333333333334)
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]
    assert metrics["support"] == 4


def test_auc_is_not_invented_for_single_class_groups() -> None:
    metrics = binary_classification_metrics(np.asarray([1, 1]), np.asarray([0.8, 0.9]))

    assert metrics["roc_auc"] is None
    assert metrics["accuracy"] == 1.0


def test_evaluation_rebuilds_artifacts_from_prediction_csv(tmp_path: Path) -> None:
    (tmp_path / "predictions").mkdir()
    (tmp_path / "plots").mkdir()
    probabilities = [0.1, 0.2, 0.4, 0.8]
    pd.DataFrame(
        {
            "sequence_id": ["a", "b", "c", "d"],
            "subject_id": ["s01", "s01", "s02", "s02"],
            "exercise_id": ["e01", "e02", "e01", "e02"],
            "target": [0, 0, 1, 1],
            "probability": probabilities,
            "predicted": [int(value >= 0.5) for value in probabilities],
        }
    ).to_csv(tmp_path / "predictions" / "toy_test.csv", index=False)

    metrics = evaluate_run(tmp_path)

    assert metrics["toy"]["test"]["support"] == 4
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "per_group_metrics.csv").is_file()
    assert (tmp_path / "plots" / "toy_test_confusion_matrix.png").is_file()
    assert (tmp_path / "predictions" / "toy_test_failures.csv").is_file()
