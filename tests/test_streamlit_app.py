from pathlib import Path

import pandas as pd
import pytest


def test_streamlit_pair_explorer_renders_verified_artifact_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for browser video conversion")
    import cv2
    import numpy as np
    from streamlit.testing.v1 import AppTest

    sample = tmp_path / "sample"
    clips = []
    for group in (21, 22):
        source = sample / f"clip-{group}.avi"
        source.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
        for index in range(3):
            writer.write(__import__("numpy").full((48, 64, 3), index * 40, dtype="uint8"))
        writer.release()
        clips.append(
            {
                "clip_id": f"lunges-g{group}-c01",
                "exercise": "Lunges",
                "group": group,
                "clip": 1,
                "relative_path": f"sample/{source.name}",
            }
        )
    (sample / "manifest.json").write_text(json.dumps({"clips": clips}))
    run = tmp_path / "run"
    (run / "predictions").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "pair_id": "lunges-g21-c01--lunges-g22-c01",
                "clip_a": "lunges-g21-c01",
                "clip_b": "lunges-g22-c01",
                "exercise": "Lunges",
                "status": "computed",
                "predicted_similarity": 0.71,
                "target_similarity": 0.68,
                "normalized_distance": 0.385662,
                "coverage_a": 0.91,
                "coverage_b": 0.87,
                "frames_a": 100,
                "frames_b": 110,
            }
        ]
    ).to_parquet(run / "predictions" / "tcn_test.parquet", index=False)
    test_metrics = {
        "mae": 0.055,
        "rmse": 0.071,
        "spearman": 0.82,
        "calibration_ece": 0.011,
        "support": 967,
        "excluded_pairs": 187,
    }
    (run / "metrics.json").write_text(
        json.dumps(
            {
                name: {"test": test_metrics}
                for name in ("direct_dtw", "tcn", "gru", "ridge", "mean")
            }
        )
    )
    monkeypatch.setenv("REHAB_DEMO_SAMPLE_ROOT", str(sample))
    monkeypatch.setenv("REHAB_DEMO_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("REHAB_DEMO_RUN_DIR", str(run))
    monkeypatch.setenv("REHAB_DEMO_CACHE_ROOT", str(tmp_path / "cache"))

    def fake_extract(video_path, cache_root, detector_factory):
        landmarks = np.zeros((3, 33, 4), dtype=np.float32)
        landmarks[:, :, :2] = 0.5
        landmarks[:, :, 3] = 1.0
        return {
            "angles": np.full((3, 10), 90.0, dtype=np.float32),
            "time_seconds": np.asarray([0.0, 0.04, 0.08]),
            "landmarks": landmarks,
            "frames": 3,
            "valid_angle_frames": 3,
            "valid_angle_coverage": 1.0,
        }

    def fake_overlay(video_path, cache_root, landmarks, role):
        from rehab_motion.demo import browser_video

        return browser_video(video_path, cache_root / "browser")

    monkeypatch.setattr("rehab_motion.demo.extract_demo_kinematics", fake_extract)
    monkeypatch.setattr("rehab_motion.demo.demo_overlay_video", fake_overlay)
    monkeypatch.setattr(
        "rehab_motion.mediapipe_adapter.prepare_pose_model",
        lambda root: {"path": root / "unused.task"},
    )
    scaler_root = (
        tmp_path
        / "ucf101/full/derived/kinematics"
        / "mediapipe-0.10.35-lite-c0.50-angles2d-v1-v0.50"
    )
    scaler_root.mkdir(parents=True)
    (scaler_root / "scaler.json").write_text(
        json.dumps({"mean": [0.0] * 10, "scale": [1.0] * 10})
    )

    script = Path(__file__).resolve().parents[1] / "app" / "Home.py"
    app = AppTest.from_file(script, default_timeout=30).run()

    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Engineering similarity"
    assert app.metric[0].value == "0.710"
    assert app.metric[1].value == "0.680"
    assert any("pair-player" in str(element.value) for element in app.html)

    app.button[0].click().run(timeout=30)

    assert not app.exception
    assert sum("pair-player" in str(element.value) for element in app.html) == 2
    assert len(app.slider) == 2
    assert len(app.image) == 4  # Two skeletons plus native-time and DTW-aligned figures.
