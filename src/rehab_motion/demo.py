"""Artifact-driven helpers for the two-video research demonstration."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from html import escape
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import sha256_file
from rehab_motion.kinematics import compute_kinematics
from rehab_motion.pose import extract_video_pose
from rehab_motion.pose_overlays import draw_pose_overlay

DEMO_MODELS = ("direct_dtw", "tcn", "gru", "ridge", "mean")


def browser_video(video_path: Path, cache_root: Path) -> Path:
    """Transcode a source once to browser-compatible H.264 without altering the original."""

    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / f"{video_path.stem}-{sha256_file(video_path)[:16]}.mp4"
    if destination.exists():
        return destination
    temporary = destination.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Browser video conversion failed: {result.stderr.strip()}")
    temporary.replace(destination)
    return destination


def demo_overlay_video(
    video_path: Path, cache_root: Path, landmarks: np.ndarray, role: str
) -> Path:
    """Render saved landmarks over every source frame and cache a browser video."""

    if role not in {"reference", "comparison"}:
        raise ValueError("Overlay role must be reference or comparison")
    colour = (182, 223, 130) if role == "reference" else (114, 189, 228)
    if landmarks.ndim != 3 or landmarks.shape[1:] != (33, 4):
        raise ValueError("Overlay landmarks must have shape (frames, 33, 4)")
    cache_root.mkdir(parents=True, exist_ok=True)
    rendered = cache_root / f"{video_path.stem}-{role}-{sha256_file(video_path)[:16]}.mp4"
    if not rendered.exists():
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"Cannot decode source video: {video_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        temporary = rendered.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot create overlay video: {temporary}")
        frame_index = 0
        try:
            while True:
                decoded, frame = capture.read()
                if not decoded:
                    break
                if frame_index >= len(landmarks):
                    raise ValueError("Source video has more frames than saved landmarks")
                writer.write(
                    draw_pose_overlay(
                        frame, landmarks[frame_index], line_color=colour, point_color=colour
                    )
                )
                frame_index += 1
            if frame_index != len(landmarks):
                raise ValueError("Source video and saved landmark counts differ")
        finally:
            capture.release()
            writer.release()
        temporary.replace(rendered)
    return browser_video(rendered, cache_root / "browser")


def synchronized_player_html(
    reference_path: Path,
    comparison_path: Path,
    reference_label: str = "Reference",
    comparison_label: str = "Comparison",
) -> str:
    """Build a self-contained two-video player with shared native-time controls."""

    reference_data = base64.b64encode(reference_path.read_bytes()).decode("ascii")
    comparison_data = base64.b64encode(comparison_path.read_bytes()).decode("ascii")
    identity = f"{reference_path.resolve()}\0{comparison_path.resolve()}".encode()
    player_id = "player-" + hashlib.sha256(identity).hexdigest()[:12]
    return f"""
    <meta charset="utf-8">
    <style>
      .pair-player {{ color:#edf5f1; font-family:sans-serif; }}
      .pair-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
      .pair-label {{ font-size:12px; letter-spacing:.12em; text-transform:uppercase;
        margin:0 0 6px; }}
      .reference-label {{ color:#82dfb6; }} .comparison-label {{ color:#e4bd72; }}
      video {{ width:100%; background:#050908; border-radius:8px; }}
      .transport {{ display:flex; gap:8px; align-items:center; margin-top:10px; }}
      button, select {{ background:#13241f; color:#edf5f1; border:1px solid #29443a;
        border-radius:6px; padding:7px 11px; cursor:pointer; }}
      input[type=range] {{ flex:1; accent-color:#82dfb6; }}
      .time {{ min-width:82px; text-align:right; font-variant-numeric:tabular-nums; }}
      .note {{ color:#a9b8b2; font-size:12px; margin-top:7px; }}
      @media(max-width:600px) {{ .pair-grid {{ grid-template-columns:1fr; }} }}
    </style>
    <div class="pair-player">
      <div class="pair-grid">
        <div><div class="pair-label reference-label">{escape(reference_label)}</div>
          <video id="{player_id}-reference-video" preload="auto" playsinline
            src="data:video/mp4;base64,{reference_data}"></video></div>
        <div><div class="pair-label comparison-label">{escape(comparison_label)}</div>
          <video id="{player_id}-comparison-video" preload="auto" playsinline
            src="data:video/mp4;base64,{comparison_data}"></video></div>
      </div>
      <div class="transport">
        <button id="{player_id}-play" type="button" aria-label="Play both videos">
          ▶ Play both</button>
        <button id="{player_id}-pause" type="button" aria-label="Pause both videos">
          Ⅱ Pause</button>
        <select id="{player_id}-rate" aria-label="Playback speed">
          <option value="0.5">0.5×</option><option value="1" selected>1×</option>
          <option value="1.5">1.5×</option><option value="2">2×</option>
        </select>
        <input id="{player_id}-timeline" type="range" min="0" max="1000" value="0"
          aria-label="Shared native-time position">
        <span class="time" id="{player_id}-time">0.00 s</span>
      </div>
      <div class="note">Shared controls use native recording time. The shorter video ends naturally.
        DTW phase alignment is a separate comparison, not synchronized recording time.</div>
    </div>
    <script>(() => {{
      const reference = document.getElementById('{player_id}-reference-video');
      const comparison = document.getElementById('{player_id}-comparison-video');
      const timeline = document.getElementById('{player_id}-timeline');
      const timeLabel = document.getElementById('{player_id}-time');
      const rate = document.getElementById('{player_id}-rate');
      function playBoth() {{
        if (reference.ended) reference.currentTime = 0;
        if (comparison.ended) comparison.currentTime = 0;
        Promise.allSettled([reference.play(), comparison.play()]);
      }}
      function pauseBoth() {{ reference.pause(); comparison.pause(); }}
      document.getElementById('{player_id}-play').addEventListener('click', playBoth);
      document.getElementById('{player_id}-pause').addEventListener('click', pauseBoth);
      rate.addEventListener('change', () => {{
        reference.playbackRate = Number(rate.value); comparison.playbackRate = Number(rate.value);
      }});
      timeline.addEventListener('input', () => {{
        const time = Number(timeline.value) / 1000;
        reference.currentTime = Math.min(time, reference.duration);
        comparison.currentTime = Math.min(time, comparison.duration);
        timeLabel.textContent = time.toFixed(2) + ' s';
      }});
      reference.addEventListener('timeupdate', () => {{
        timeline.value = String(Math.round(reference.currentTime * 1000));
        timeLabel.textContent = reference.currentTime.toFixed(2) + ' s';
      }});
    }})();</script>
    """


def available_test_clips(dataset_root: Path, data_root: Path | None = None) -> pd.DataFrame:
    """List locally available UCF test clips without assuming performer identity."""

    source_root = data_root or dataset_root
    manifest_path = dataset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for clip in manifest["clips"]:
        path = source_root / clip["relative_path"]
        if 21 <= int(clip["group"]) <= 25 and path.is_file():
            rows.append({**clip, "video_path": str(path)})
    columns = ["clip_id", "exercise", "group", "clip", "relative_path", "video_path"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["exercise", "group", "clip"]
    ).reset_index(drop=True)


def available_demo_clips(data_root: Path, sample_root: Path | None = None) -> pd.DataFrame:
    """Prefer sample videos, then use full-data held-out videos when necessary."""

    dataset_root = data_root / "ucf101"
    clips = pd.DataFrame()
    sample_root = sample_root or dataset_root / "sample"
    if (sample_root / "manifest.json").is_file():
        clips = available_test_clips(sample_root, data_root=data_root)
    full_root = dataset_root / "full"
    if clips.empty and (full_root / "manifest.json").is_file():
        clips = available_test_clips(full_root, data_root=data_root)
    return clips


def load_model_predictions(run_dir: Path, model: str) -> pd.DataFrame:
    """Load one full-run held-out prediction table, including excluded pairs."""

    if model not in DEMO_MODELS:
        raise ValueError(f"Unknown demonstration model: {model}")
    path = run_dir / "predictions" / f"{model}_test.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing full-run test predictions: {path}")
    return pd.read_parquet(path)


def find_pair(predictions: pd.DataFrame, clip_a: str, clip_b: str) -> pd.Series:
    """Find an unordered pair exactly once; never substitute a different pair."""

    matches = predictions[
        ((predictions["clip_a"] == clip_a) & (predictions["clip_b"] == clip_b))
        | ((predictions["clip_a"] == clip_b) & (predictions["clip_b"] == clip_a))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"No held-out prediction exists for {clip_a} and {clip_b}; "
            "select two different test clips from the same exercise."
        )
    return matches.iloc[0]


def load_test_metrics(run_dir: Path, model: str) -> dict[str, Any]:
    """Read held-out aggregate metrics from the selected full-run artifact."""

    path = run_dir / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing full-run metrics: {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return dict(metrics[model]["test"])


def extract_demo_kinematics(
    video_path: Path,
    cache_root: Path,
    detector_factory: Any,
) -> dict[str, Any]:
    """Extract one video on demand and resume only a matching source/cache pair."""

    source_hash = sha256_file(video_path)
    cache_dir = cache_root / f"{video_path.stem}-{source_hash[:16]}"
    pose_path = cache_dir / "pose.npz"
    kinematics_path = cache_dir / "kinematics.npz"
    metadata_path = cache_dir / "metadata.json"
    if not (pose_path.exists() and kinematics_path.exists() and metadata_path.exists()):
        with detector_factory() as detector:
            extractor_id = f"mediapipe-{version('mediapipe')}-lite-c0.50"
            video = extract_video_pose(
                video_path,
                pose_path,
                detector,
                source_sha256=source_hash,
                extractor_id=extractor_id,
            )
        with np.load(pose_path) as pose:
            angles, velocity, kinematic_metadata = compute_kinematics(
                pose["landmarks"],
                width=int(video["width"]),
                height=int(video["height"]),
                time_seconds=pose["time_seconds"],
            )
            detected = pose["detected"].copy()
            time_seconds = pose["time_seconds"].copy()
        np.savez_compressed(
            kinematics_path,
            angles=angles,
            angular_velocity=velocity,
            angle_valid=kinematic_metadata["angle_valid"],
            time_seconds=time_seconds,
            detected=detected,
        )
        write_json(
            metadata_path,
            {
                **video,
                "source_sha256": source_hash,
                "valid_angle_frames": int(kinematic_metadata["angle_valid"].any(axis=1).sum()),
            },
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(pose_path) as saved_pose:
        landmarks = saved_pose["landmarks"].copy()
    with np.load(kinematics_path) as saved:
        return {
            **metadata,
            **{name: saved[name].copy() for name in saved.files},
            "landmarks": landmarks,
            "valid_angle_coverage": metadata["valid_angle_frames"] / metadata["frames"],
        }
