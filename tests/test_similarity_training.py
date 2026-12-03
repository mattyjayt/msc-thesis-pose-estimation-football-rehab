import json

import numpy as np
import pandas as pd
import torch

from rehab_motion.config import ExperimentConfig
from rehab_motion.dtw import run_dtw_baselines
from rehab_motion.pairs import assign_source_split
from rehab_motion.similarity_models import SymmetricSimilarityNetwork
from rehab_motion.similarity_training import train_similarity_models


def test_similarity_training_exports_frozen_models_and_shared_evaluation(tmp_path) -> None:
    rows = []
    for group in range(1, 7):
        for clip in (1, 2):
            clip_id = f"squat-g{group:02d}-c{clip:02d}"
            angles = np.asarray(
                [[group, 0.5], [group + 0.1 * clip, 0.7], [group, 0.5]],
                dtype=np.float32,
            )
            if group == 6 and clip == 2:
                angles[:] = np.nan
            np.savez(tmp_path / f"{clip_id}.npz", angles=angles, time_seconds=[0, 0.1, 0.2])
            rows.append(
                {
                    "clip_id": clip_id,
                    "exercise": "Squat",
                    "group": group,
                    "sequence_path": f"{clip_id}.npz",
                }
            )
    split = assign_source_split(
        pd.DataFrame(rows),
        train_groups=[1, 2],
        validation_groups=[3, 4],
        test_groups=[5, 6],
    )
    dtw = run_dtw_baselines(
        tmp_path,
        split,
        tmp_path / "dtw",
        minimum_coverage=0.5,
        minimum_frames=2,
    )
    experiment = ExperimentConfig.model_validate(
        {
            "name": "synthetic-similarity",
            "seed": 11,
            "data": {"dataset": "ucf101", "profile": "full"},
            "temporal": {
                "max_epochs": 1,
                "batch_size": 2,
                "channels": 4,
                "patience": 1,
            },
            "runtime": {"device": "cpu"},
            "paths": {
                "data_root": tmp_path,
                "artifact_root": tmp_path / "artifacts",
                "cache_root": tmp_path / "cache",
            },
        }
    )
    result = train_similarity_models(
        experiment,
        dtw_root=dtw["output_root"],
        output_root=tmp_path / "learned",
        model_names=["gru", "tcn"],
    )
    assert set(result["metrics"]) == {"direct_dtw", "mean", "ridge", "gru", "tcn"}
    assert result["metrics"]["direct_dtw"]["test"]["mae"] == 0.0
    assert result["metrics"]["mean"]["test"]["spearman"] is None
    prediction_path = tmp_path / "learned" / "predictions" / "gru_test.parquet"
    assert prediction_path.exists()
    saved_predictions = pd.read_parquet(prediction_path)
    excluded = saved_predictions.loc[saved_predictions["status"] != "computed"]
    assert len(excluded) == 3
    assert excluded["predicted_similarity"].isna().all()
    assert (tmp_path / "learned" / "failure_strata.csv").exists()
    assert (tmp_path / "learned" / "calibration_bins.csv").exists()
    manifest = json.loads((tmp_path / "learned" / "run.json").read_text())
    assert manifest["evaluation"]["test_used_for_selection"] is False
    assert manifest["status"] == "completed"

    checkpoint = torch.load(
        tmp_path / "learned" / "models" / "gru.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = SymmetricSimilarityNetwork(
        architecture="gru",
        angle_channels=2,
        channels=4,
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    assert checkpoint["best_epoch"] == 1
