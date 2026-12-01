"""Reproducible baseline training and prediction export."""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from rehab_motion.artifacts import create_run_directory, write_json
from rehab_motion.baselines import MajorityBaseline, fit_logistic_baseline
from rehab_motion.config import ExperimentConfig
from rehab_motion.data.splits import SPLITS
from rehab_motion.evaluation import evaluate_run


def train_baselines(
    experiment: ExperimentConfig,
    *,
    model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Fit on train rows and export identical train/validation/test prediction contracts."""

    selected_models = model_names or ["majority", "logistic"]
    unknown = set(selected_models) - {"majority", "logistic"}
    if unknown:
        raise ValueError(f"Unknown baseline models: {sorted(unknown)}")
    dataset_root = experiment.paths.data_root / "ui_prmd" / "reduced"
    feature_root = dataset_root / "derived" / "features" / "statistical_v1"
    metadata = pd.read_parquet(feature_root / "index.parquet")
    with np.load(feature_root / "features.npz") as arrays:
        matrix = np.asarray(arrays["values"], dtype=np.float32)
        sequence_ids = arrays["sequence_ids"].tolist()
    if sequence_ids != metadata["sequence_id"].tolist():
        raise ValueError("Feature matrix order does not match its sequence index")

    targets = (metadata["label"] == "correct").to_numpy(dtype=np.int64)
    train_mask = metadata["split"] == "train"
    run_dir = create_run_directory(experiment.paths.artifact_root, experiment.name)
    (run_dir / "models").mkdir()
    write_json(
        run_dir / "run.json",
        {
            "name": experiment.name,
            "status": "running",
            "dataset": "ui-prmd-reduced",
            "models": selected_models,
            "seed": experiment.seed,
            "config": experiment.model_dump(mode="json"),
            "evaluation": {
                "split": "fixed_subject_holdout_v1",
                "test_subjects": experiment.subject_split.test_subjects,
                "threshold": 0.5,
                "threshold_tuned_on_test": False,
            },
        },
    )

    for model_name in selected_models:
        if model_name == "majority":
            model: Any = MajorityBaseline().fit(targets[train_mask])
        else:
            model = fit_logistic_baseline(
                matrix[train_mask], targets[train_mask], seed=experiment.seed
            )
        with (run_dir / "models" / f"{model_name}.pkl").open("wb") as model_file:
            pickle.dump(model, model_file)
        for split in SPLITS:
            split_mask = metadata["split"] == split
            probabilities = model.predict_proba(matrix[split_mask])[:, 1]
            predictions = metadata.loc[split_mask].copy()
            predictions["target"] = targets[split_mask]
            predictions["probability"] = probabilities
            predictions["predicted"] = (probabilities >= 0.5).astype(np.int64)
            predictions["correct_prediction"] = (
                predictions["target"] == predictions["predicted"]
            )
            predictions.to_csv(
                run_dir / "predictions" / f"{model_name}_{split}.csv", index=False
            )

    metrics = evaluate_run(run_dir)
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "completed"
    manifest["feature_count"] = matrix.shape[1]
    manifest["sequence_count"] = len(metadata)
    write_json(manifest_path, manifest)
    return {"run_dir": run_dir, "metrics": metrics}
