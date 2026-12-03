import numpy as np
import pandas as pd

from rehab_motion.dtw import run_dtw_baselines
from rehab_motion.pairs import assign_source_split


def test_dtw_baseline_preserves_exclusions_and_evaluates_held_out_groups(tmp_path) -> None:
    rows = []
    for group in range(1, 7):
        for clip in (1, 2):
            clip_id = f"squat-g{group:02d}-c{clip:02d}"
            values = np.full((3, 2), float(group), dtype=np.float32)
            if group == 6 and clip == 2:
                values[0] = np.nan
            np.savez(tmp_path / f"{clip_id}.npz", angles=values, time_seconds=[0.0, 0.1, 0.2])
            rows.append(
                {
                    "clip_id": clip_id,
                    "exercise": "Squat",
                    "group": group,
                    "sequence_path": f"{clip_id}.npz",
                }
            )
    for clip_id, values in (
        ("disjoint-left", [[0.0, np.nan], [0.0, np.nan]]),
        ("disjoint-right", [[np.nan, 1.0], [np.nan, 1.0]]),
    ):
        np.savez(
            tmp_path / f"{clip_id}.npz",
            angles=np.asarray(values, dtype=np.float32),
            time_seconds=[0.0, 0.1],
        )
        rows.append(
            {
                "clip_id": clip_id,
                "exercise": "Disjoint",
                "group": 7,
                "sequence_path": f"{clip_id}.npz",
            }
        )
    split = assign_source_split(
        pd.DataFrame(rows),
        train_groups=[1, 2, 7],
        validation_groups=[3, 4],
        test_groups=[5, 6],
    )
    result = run_dtw_baselines(
        tmp_path,
        split,
        tmp_path / "run",
        minimum_coverage=0.7,
        minimum_frames=2,
        window_fraction=0.2,
    )
    predictions = result["predictions"]
    assert (predictions["status"] == "insufficient_quality").sum() == 3
    disjoint = predictions.loc[predictions["exercise"] == "Disjoint"].iloc[0]
    assert disjoint["status"] == "no_shared_dtw_path"
    assert np.isnan(disjoint["normalized_distance"])
    computed_rows = predictions.loc[predictions["status"] == "computed"]
    assert computed_rows["dtw_ms"].notna().all()
    assert (computed_rows["dtw_ms"] >= 0).all()
    assert predictions.loc[predictions["status"] == "insufficient_quality", "dtw_ms"].isna().all()
    assert result["metrics"]["validation"]["roc_auc"] == 1.0
    assert result["metrics"]["test"]["roc_auc"] == 1.0
    assert result["metrics"]["test"]["balanced_accuracy"] == 1.0
    assert (tmp_path / "run" / "pair_predictions.parquet").exists()
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "dtw_overview.png").exists()
