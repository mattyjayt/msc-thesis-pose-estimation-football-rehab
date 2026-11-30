from pathlib import Path

import pytest

from rehab_motion.config import ExperimentConfig, load_config


def test_load_config_resolves_relative_paths_against_project_root(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        "name: smoke\n"
        "seed: 42\n"
        "data:\n"
        "  dataset: ucf101\n"
        "  profile: sample\n"
        "runtime:\n"
        "  device: auto\n",
        encoding="utf-8",
    )

    config = load_config(config_path, project_root=tmp_path)

    assert config.name == "smoke"
    assert config.data.profile == "sample"
    assert config.paths.data_root == tmp_path / "data"
    assert config.subject_split.validation_subjects == ["s07", "s08"]
    assert config.subject_split.test_subjects == ["s09", "s10"]


def test_invalid_profile_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(
            {
                "name": "bad-profile",
                "data": {"dataset": "ucf101", "profile": "tiny"},
            }
        )
