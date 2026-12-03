from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rehab_motion.demo import (
    available_demo_clips,
    available_test_clips,
    browser_video,
    demo_overlay_video,
    extract_demo_kinematics,
    find_pair,
    load_model_predictions,
    load_test_metrics,
    synchronized_player_html,
)


def test_available_test_clips_uses_only_existing_held_out_sources(tmp_path: Path) -> None:
    import json

    sample = tmp_path / "ucf101" / "sample"
    sample.mkdir(parents=True)
    clips = []
    for group in (20, 21, 22):
        path = sample / f"clip-{group}.avi"
        if group != 22:
            path.write_bytes(b"video")
        clips.append(
            {
                "clip_id": f"lunge-g{group}-c01",
                "exercise": "Lunges",
                "group": group,
                "clip": 1,
                "relative_path": f"ucf101/sample/clip-{group}.avi",
            }
        )
    (sample / "manifest.json").write_text(json.dumps({"clips": clips}))

    result = available_test_clips(sample, data_root=tmp_path)

    assert result["clip_id"].tolist() == ["lunge-g21-c01"]
    assert result.loc[0, "video_path"] == str(sample / "clip-21.avi")


def test_available_demo_clips_falls_back_to_full_dataset(tmp_path: Path) -> None:
    import json

    for profile, group in (("sample", 1), ("full", 21)):
        root = tmp_path / "ucf101" / profile
        root.mkdir(parents=True)
        video = root / f"clip-{group}.avi"
        video.write_bytes(b"video")
        clip = {
            "clip_id": f"lunge-g{group}-c01",
            "exercise": "Lunges",
            "group": group,
            "clip": 1,
            "relative_path": f"ucf101/{profile}/clip-{group}.avi",
        }
        (root / "manifest.json").write_text(json.dumps({"clips": [clip]}))

    result = available_demo_clips(tmp_path)

    assert result["clip_id"].tolist() == ["lunge-g21-c01"]
    assert result.loc[0, "video_path"] == str(tmp_path / "ucf101/full/clip-21.avi")


def test_pair_lookup_is_symmetric_and_preserves_exclusions(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "pair_id": "a--b",
                "clip_a": "a",
                "clip_b": "b",
                "exercise": "Lunges",
                "status": "computed",
                "predicted_similarity": 0.71,
                "target_similarity": 0.68,
            },
            {
                "pair_id": "a--c",
                "clip_a": "a",
                "clip_b": "c",
                "exercise": "Lunges",
                "status": "insufficient_quality",
                "predicted_similarity": np.nan,
                "target_similarity": np.nan,
            },
        ]
    )
    (tmp_path / "predictions").mkdir()
    frame.to_parquet(tmp_path / "predictions" / "tcn_test.parquet", index=False)

    loaded = load_model_predictions(tmp_path, "tcn")
    computed = find_pair(loaded, "b", "a")
    excluded = find_pair(loaded, "c", "a")

    assert computed["predicted_similarity"] == pytest.approx(0.71)
    assert computed["target_similarity"] == pytest.approx(0.68)
    assert excluded["status"] == "insufficient_quality"
    assert np.isnan(excluded["predicted_similarity"])
    with pytest.raises(ValueError, match="No held-out prediction"):
        find_pair(loaded, "a", "missing")


def test_metrics_are_loaded_from_selected_model_artifacts(tmp_path: Path) -> None:
    import json

    (tmp_path / "metrics.json").write_text(
        json.dumps({"tcn": {"test": {"mae": 0.055, "support": 967}}})
    )

    metrics = load_test_metrics(tmp_path, "tcn")

    assert metrics == {"mae": 0.055, "support": 967}


def test_demo_kinematics_preserves_missing_frames_and_resumes_cache(
    tmp_path: Path,
) -> None:
    import cv2

    video_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48)
    )
    for index in range(3):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()

    class StubDetector:
        calls = 0
        extractor_id = "stub-v1"
        minimum_confidence = 0.5

        def __init__(self) -> None:
            self.values = np.full((33, 4), 0.5, dtype=np.float32)
            self.values[:, 0] = (np.arange(33) % 4) / 33
            self.values[:, 1] = (np.arange(33) % 5) / 33

        def __enter__(self) -> "StubDetector":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def detect(self, rgb: np.ndarray, timestamp_ms: int) -> object:
            from rehab_motion.pose import PoseDetection

            type(self).calls += 1
            if timestamp_ms == 40:
                return PoseDetection.missing()
            return PoseDetection(self.values, self.values)

    first = extract_demo_kinematics(video_path, tmp_path / "cache", StubDetector)
    second = extract_demo_kinematics(video_path, tmp_path / "cache", StubDetector)

    assert StubDetector.calls == 3
    assert first["frames"] == 3
    assert first["valid_angle_frames"] == 2
    assert np.isnan(first["angles"][1]).all()
    assert first["landmarks"].shape == (3, 33, 4)
    assert np.isnan(first["landmarks"][1, :, :3]).all()
    assert np.all(first["landmarks"][1, :, 3] == 0.0)
    np.testing.assert_array_equal(first["angle_valid"], second["angle_valid"])
    np.testing.assert_allclose(first["time_seconds"], [0.0, 0.04, 0.08])


def test_browser_video_is_cached_h264_with_every_source_frame(tmp_path: Path) -> None:
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for browser video conversion")
    import cv2

    source = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    for index in range(3):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()

    output = browser_video(source, tmp_path / "cache")
    resumed = browser_video(source, tmp_path / "cache")
    capture = cv2.VideoCapture(str(output))

    assert output == resumed
    assert output.suffix == ".mp4"
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    capture.release()


def test_demo_overlay_uses_saved_landmarks_and_cached_browser_video(tmp_path: Path) -> None:
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for browser video conversion")
    import cv2

    source = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    for index in range(3):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()
    landmarks = np.full((3, 33, 4), np.nan, dtype=np.float32)
    for frame in (0, 2):
        landmarks[frame, :, :2] = 0.5
        landmarks[frame, :, 2:] = 1.0

    output = demo_overlay_video(source, tmp_path / "cache", landmarks, role="reference")
    resumed = demo_overlay_video(source, tmp_path / "cache", landmarks, role="reference")
    capture = cv2.VideoCapture(str(output))
    decoded, frame = capture.read()

    assert output == resumed
    assert output.suffix == ".mp4"
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert decoded and np.any(frame != 0)
    capture.release()


def test_synchronized_player_embeds_both_videos_and_shared_controls(tmp_path: Path) -> None:
    reference = tmp_path / "reference.mp4"
    comparison = tmp_path / "comparison.mp4"
    reference.write_bytes(b"reference")
    comparison.write_bytes(b"comparison")

    html = synchronized_player_html(reference, comparison)

    assert 'id="reference-video"' not in html
    assert "-reference-video\"" in html
    assert '<meta charset="utf-8">' in html
    assert "-comparison-video\"" in html
    assert "data:video/mp4;base64,cmVmZXJlbmNl" in html
    assert "data:video/mp4;base64,Y29tcGFyaXNvbg==" in html
    assert "playBoth" in html and "pauseBoth" in html
    assert "<script>(() => {" in html
    assert "reference.currentTime = Math.min(time, reference.duration)" in html
    assert "comparison.currentTime = Math.min(time, comparison.duration)" in html

    other = tmp_path / "other.mp4"
    other.write_bytes(b"other")
    second = synchronized_player_html(reference, other)
    first_prefix = html.split('id="', 1)[1].split("-reference-video", 1)[0]
    second_prefix = second.split('id="', 1)[1].split("-reference-video", 1)[0]
    assert first_prefix != second_prefix
