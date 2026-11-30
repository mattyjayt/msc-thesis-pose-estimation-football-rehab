"""Deterministic UCF101 sample/full manifests for the four legacy exercises."""

from __future__ import annotations

import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import rarfile

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import download_file, sha256_file

UCF101_URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
EXERCISES = ("BenchPress", "BodyWeightSquats", "Lunges", "PullUps")
CLIP_PATTERN = re.compile(
    r"^UCF-101/(?P<exercise>[^/]+)/v_(?P=exercise)_g(?P<group>\d{2})_c(?P<clip>\d{2})\.avi$"
)


@dataclass(frozen=True, order=True)
class UCFClip:
    """A source clip and its leakage-prevention group identifier."""

    archive_path: str
    exercise: str
    group: int
    clip: int


def parse_clip(archive_path: str) -> UCFClip | None:
    match = CLIP_PATTERN.match(archive_path)
    if not match or match.group("exercise") not in EXERCISES:
        return None
    return UCFClip(
        archive_path=archive_path,
        exercise=match.group("exercise"),
        group=int(match.group("group")),
        clip=int(match.group("clip")),
    )


def select_ucf101_clips(
    archive_paths: list[str], profile: Literal["sample", "full"]
) -> list[UCFClip]:
    """Select one clip per source group for sample, or every relevant clip for full."""

    clips = sorted(clip for path in archive_paths if (clip := parse_clip(path)) is not None)
    if profile == "full":
        if not clips:
            raise ValueError("UCF101 archive contains none of the four required exercises")
        return clips
    selected = []
    for exercise in EXERCISES:
        for group in range(1, 26):
            candidates = [
                clip for clip in clips if clip.exercise == exercise and clip.group == group
            ]
            if not candidates:
                raise ValueError(f"UCF101 archive is missing {exercise} source group g{group:02d}")
            selected.append(candidates[0])
    return selected


def build_manifest(clips: list[UCFClip], profile: str, data_root: Path) -> dict:
    """Build a stable JSON-serializable manifest independent of machine paths."""

    return {
        "schema_version": 1,
        "dataset": "ucf101",
        "profile": profile,
        "source_url": UCF101_URL,
        "split_policy": "ucf101_source_group",
        "clip_count": len(clips),
        "clips": [
            {
                **asdict(clip),
                "clip_id": f"{clip.exercise.lower()}-g{clip.group:02d}-c{clip.clip:02d}",
                "relative_path": str(
                    Path("ucf101") / profile / clip.exercise / Path(clip.archive_path).name
                ),
            }
            for clip in clips
        ],
    }


def download_ucf101(
    data_root: Path,
    cache_root: Path,
    profile: Literal["sample", "full"],
) -> Path:
    """Download the official archive and extract only clips required by the profile."""

    try:
        rarfile.tool_setup()
    except rarfile.RarCannotExec as error:
        raise RuntimeError(
            "A RAR extractor is required. Install unar, unrar, 7z, or bsdtar before downloading."
        ) from error

    archive_path = download_file(UCF101_URL, cache_root / "downloads" / "UCF101.rar")
    with rarfile.RarFile(archive_path) as archive:
        selected = select_ucf101_clips(archive.namelist(), profile)
        manifest = build_manifest(selected, profile, data_root)
        info_by_name = {info.filename: info for info in archive.infolist()}
        for clip_metadata in manifest["clips"]:
            destination = data_root / clip_metadata["relative_path"]
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".avi.part")
                with archive.open(info_by_name[clip_metadata["archive_path"]]) as source:
                    with temporary.open("wb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                temporary.replace(destination)
            clip_metadata["sha256"] = sha256_file(destination)

    manifest_path = data_root / "ucf101" / profile / "manifest.json"
    write_json(manifest_path, manifest)
    print(f"UCF101 {profile}: {len(selected)} clips; manifest={manifest_path}")
    return manifest_path
