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
    split = assign_source_split(
        pd.DataFrame(rows),
        train_groups=[1, 2],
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
    assert result["metrics"]["validation"]["roc_auc"] == 1.0
    assert result["metrics"]["test"]["roc_auc"] == 1.0
    assert result["metrics"]["test"]["balanced_accuracy"] == 1.0
    assert (tmp_path / "run" / "pair_predictions.parquet").exists()
    assert (tmp_path / "run" / "metrics.json").exists()
    assert (tmp_path / "run" / "dtw_overview.png").exists()
