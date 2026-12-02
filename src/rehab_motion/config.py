"""Typed experiment configuration and portable storage paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class DataConfig(BaseModel):
    """Dataset selection shared by local and remote runs."""

    model_config = ConfigDict(extra="forbid")

    dataset: Literal["ucf101", "ui_prmd"]
    profile: Literal["sample", "reduced", "full"]


class PoseConfig(BaseModel):
    """Bounded MediaPipe extraction; full profile uses max_clips: null."""

    model_config = ConfigDict(extra="forbid")

    max_clips: int | None = Field(default=5, ge=1)
    minimum_confidence: float = Field(default=0.5, ge=0, le=1)


class SimilarityConfig(BaseModel):
    """Leakage-safe pair construction and transparent DTW settings."""

    model_config = ConfigDict(extra="forbid")

    visibility_threshold: float = Field(default=0.5, ge=0, le=1)
    train_groups: list[int] = Field(default_factory=lambda: list(range(1, 16)))
    validation_groups: list[int] = Field(default_factory=lambda: list(range(16, 21)))
    test_groups: list[int] = Field(default_factory=lambda: list(range(21, 26)))
    minimum_coverage: float = Field(default=0.5, ge=0, le=1)
    minimum_frames: int = Field(default=20, ge=2)
    dtw_window_fraction: float = Field(default=0.2, ge=0, le=1)


class SubjectSplitConfig(BaseModel):
    """Fixed subject-disjoint partitions for UI-PRMD evaluation."""

    model_config = ConfigDict(extra="forbid")

    train_subjects: list[str] = Field(
        default_factory=lambda: [f"s{subject:02d}" for subject in range(1, 7)]
    )
    validation_subjects: list[str] = Field(default_factory=lambda: ["s07", "s08"])
    test_subjects: list[str] = Field(default_factory=lambda: ["s09", "s10"])


class TemporalConfig(BaseModel):
    """Small, reproducible temporal-model training settings."""

    model_config = ConfigDict(extra="forbid")

    max_epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=0.001, gt=0)
    weight_decay: float = Field(default=0.0001, ge=0)
    patience: int = Field(default=5, ge=1)
    channels: int = Field(default=64, ge=4)
    dropout: float = Field(default=0.2, ge=0, lt=1)


class RuntimeConfig(BaseModel):
    """Requested compute backend."""

    model_config = ConfigDict(extra="forbid")

    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


class ProjectPaths(BaseModel):
    """Machine-specific roots; these are never derived from a home-directory literal."""

    data_root: Path
    artifact_root: Path
    cache_root: Path

    @classmethod
    def from_environment(cls, project_root: Path) -> ProjectPaths:
        return cls(
            data_root=Path(os.environ.get("REHAB_DATA_ROOT", project_root / "data")),
            artifact_root=Path(
                os.environ.get("REHAB_ARTIFACT_ROOT", project_root / "artifacts")
            ),
            cache_root=Path(os.environ.get("REHAB_CACHE_ROOT", project_root / ".cache")),
        )


class ExperimentConfig(BaseModel):
    """Minimal validated configuration for every reproducible experiment."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    data: DataConfig
    pose: PoseConfig = Field(default_factory=PoseConfig)
    similarity: SimilarityConfig = Field(default_factory=SimilarityConfig)
    subject_split: SubjectSplitConfig = Field(default_factory=SubjectSplitConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    paths: ProjectPaths


def load_config(config_path: Path, project_root: Path | None = None) -> ExperimentConfig:
    """Load YAML and resolve default paths against the repository, not the caller's cwd."""

    root = project_root or Path(__file__).resolve().parents[2]
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    raw["paths"] = ProjectPaths.from_environment(root)
    return ExperimentConfig.model_validate(raw)
