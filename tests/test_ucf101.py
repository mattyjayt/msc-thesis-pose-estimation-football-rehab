from pathlib import Path

import pytest

from rehab_motion.data.ucf101 import UCF101_URL, build_manifest, select_ucf101_clips


def test_official_archive_url_targets_the_rar_file() -> None:
    assert UCF101_URL == "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"


def archive_names() -> list[str]:
    names = []
    for exercise in ("BenchPress", "Lunges", "PullUps", "BodyWeightSquats"):
        for group in range(1, 26):
            for clip in (1, 2):
                names.append(f"UCF-101/{exercise}/v_{exercise}_g{group:02d}_c{clip:02d}.avi")
    names.append("UCF-101/Archery/v_Archery_g01_c01.avi")
    return names


def test_sample_is_100_clips_with_every_source_group() -> None:
    selected = select_ucf101_clips(archive_names(), "sample")

    assert len(selected) == 100
    assert {clip.exercise for clip in selected} == {
        "BenchPress",
        "BodyWeightSquats",
        "Lunges",
        "PullUps",
    }
    for exercise in {clip.exercise for clip in selected}:
        exercise_clips = [clip for clip in selected if clip.exercise == exercise]
        assert len(exercise_clips) == 25
        assert {clip.group for clip in exercise_clips} == set(range(1, 26))
        assert {clip.clip for clip in exercise_clips} == {1}


def test_full_selects_only_the_four_rehab_exercises() -> None:
    selected = select_ucf101_clips(archive_names(), "full")

    assert len(selected) == 200
    assert not any("Archery" in clip.archive_path for clip in selected)


def test_sample_fails_if_a_source_group_is_missing() -> None:
    names = [name for name in archive_names() if "BodyWeightSquats_g07" not in name]

    with pytest.raises(ValueError, match="BodyWeightSquats.*g07"):
        select_ucf101_clips(names, "sample")


def test_manifest_is_deterministic_and_relative(tmp_path: Path) -> None:
    selected = select_ucf101_clips(archive_names(), "sample")

    first = build_manifest(selected, "sample", tmp_path)
    second = build_manifest(selected, "sample", tmp_path)

    assert first == second
    assert first["schema_version"] == 1
    assert first["clips"][0]["relative_path"].startswith("ucf101/sample/")
    assert "UCF-101/" not in first["clips"][0]["relative_path"]
