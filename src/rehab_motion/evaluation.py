"""Consistent binary execution metrics for every baseline and temporal model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from rehab_motion.artifacts import write_json
from rehab_motion.data.splits import SPLITS


def binary_classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute fixed-threshold metrics; single-class AUC is explicitly undefined."""

    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    class_recalls = [
        float(matrix[index, index] / matrix[index].sum())
        for index in range(2)
        if matrix[index].sum() > 0
    ]
    balanced_accuracy = float(np.mean(class_recalls))
    try:
        auc: float | None = (
            float(roc_auc_score(targets, probabilities))
            if np.unique(targets).size == 2
            else None
        )
    except ValueError:
        auc = None
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    cross_entropy = -np.mean(
        targets * np.log(clipped) + (1 - targets) * np.log(1.0 - clipped)
    )
    return {
        "support": len(targets),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": balanced_accuracy,
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "roc_auc": auc,
        "log_loss": float(cross_entropy),
        "threshold": threshold,
        "confusion_matrix": matrix.tolist(),
        "true_negative": int(matrix[0, 0]),
        "false_positive": int(matrix[0, 1]),
        "false_negative": int(matrix[1, 0]),
        "true_positive": int(matrix[1, 1]),
    }


def _save_confusion_plot(matrix: list[list[int]], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues", vmin=0)
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row][column]), ha="center", va="center")
    axis.set(
        title=title,
        xlabel="Predicted",
        ylabel="Actual",
        xticks=[0, 1],
        xticklabels=["Incorrect", "Correct"],
        yticks=[0, 1],
        yticklabels=["Incorrect", "Correct"],
    )
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_run(run_dir: Path) -> dict[str, Any]:
    """Recompute every report from saved predictions, independently of model code."""

    prediction_frames: dict[tuple[str, str], pd.DataFrame] = {}
    for path in sorted((run_dir / "predictions").glob("*.csv")):
        model_name, separator, split = path.stem.rpartition("_")
        if separator and split in SPLITS:
            prediction_frames[(model_name, split)] = pd.read_csv(path)
    if not prediction_frames:
        raise ValueError(f"No model prediction files found in {run_dir / 'predictions'}")

    metrics: dict[str, Any] = {}
    group_records: list[dict[str, Any]] = []
    for (model_name, split), frame in prediction_frames.items():
        targets = frame["target"].to_numpy(dtype=np.int64)
        probabilities = frame["probability"].to_numpy(dtype=np.float64)
        result = binary_classification_metrics(targets, probabilities)
        metrics.setdefault(model_name, {})[split] = result
        for group_column, group_type in [
            ("subject_id", "subject"),
            ("exercise_id", "exercise"),
        ]:
            for group, subset in frame.groupby(group_column):
                group_metrics = binary_classification_metrics(
                    subset["target"].to_numpy(dtype=np.int64),
                    subset["probability"].to_numpy(dtype=np.float64),
                )
                group_records.append(
                    {
                        "model": model_name,
                        "split": split,
                        "group_type": group_type,
                        "group": group,
                        **group_metrics,
                    }
                )
        if split == "test":
            _save_confusion_plot(
                result["confusion_matrix"],
                f"{model_name} · unseen-subject test",
                run_dir / "plots" / f"{model_name}_test_confusion_matrix.png",
            )
            failures = frame.loc[frame["target"] != frame["predicted"]].copy()
            failures["error_type"] = np.where(
                failures["target"] == 1, "false_negative", "false_positive"
            )
            failures["confidence"] = 2.0 * np.abs(failures["probability"] - 0.5)
            failures.sort_values("confidence", ascending=False).to_csv(
                run_dir / "predictions" / f"{model_name}_test_failures.csv", index=False
            )

    write_json(run_dir / "metrics.json", metrics)
    pd.DataFrame(group_records).to_csv(run_dir / "per_group_metrics.csv", index=False)

    metric_names = ["balanced_accuracy", "macro_f1", "roc_auc"]
    models = sorted(name for name in metrics if "test" in metrics[name])
    if models:
        figure, axis = plt.subplots(figsize=(9, 4))
        width = 0.35
        for model_position, model_name in enumerate(models):
            values = [metrics[model_name]["test"][name] for name in metric_names]
            positions = [
                index + (model_position - (len(models) - 1) / 2) * width
                for index in range(len(metric_names))
            ]
            axis.bar(positions, values, width=width, label=model_name)
        axis.set(
            title="Unseen-subject test comparison",
            ylabel="Score",
            ylim=(0, 1),
            xticks=range(len(metric_names)),
            xticklabels=["Balanced accuracy", "Macro-F1", "AUROC"],
        )
        axis.legend()
        figure.tight_layout()
        figure.savefig(run_dir / "plots" / "baseline_comparison.png", dpi=150)
        plt.close(figure)
    return metrics
