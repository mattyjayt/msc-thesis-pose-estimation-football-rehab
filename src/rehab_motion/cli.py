"""Command-line entry points for environment checks and workspace creation."""

import json
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import typer

from rehab_motion.artifacts import create_run_directory
from rehab_motion.config import ProjectPaths, load_config
from rehab_motion.data.manifest import validate_manifest
from rehab_motion.data.preprocessing import fit_standardize_sequences
from rehab_motion.data.splits import save_subject_split
from rehab_motion.data.ucf101 import download_ucf101
from rehab_motion.data.ui_prmd import download_ui_prmd
from rehab_motion.data.ui_prmd_adapter import prepare_ui_prmd
from rehab_motion.evaluation import evaluate_run
from rehab_motion.features import build_ui_prmd_features
from rehab_motion.mediapipe_adapter import MediaPipePoseDetector, prepare_pose_model
from rehab_motion.pose import extract_pose_dataset
from rehab_motion.pose_overlays import export_pose_overlay
from rehab_motion.runtime import RequestedDevice, inspect_runtime
from rehab_motion.temporal_training import train_temporal_models
from rehab_motion.training import train_baselines

app = typer.Typer(help="Rehab Motion v3 research utilities", no_args_is_help=True)
data_app = typer.Typer(help="Dataset acquisition and validation", no_args_is_help=True)
features_app = typer.Typer(help="Deterministic sequence features", no_args_is_help=True)
pose_app = typer.Typer(help="Video-to-pose extraction", no_args_is_help=True)
overlays_app = typer.Typer(help="Selected pose-overlay exports", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(pose_app, name="pose")
app.add_typer(overlays_app, name="overlays")


@app.command()
def doctor(
    device: Annotated[RequestedDevice, typer.Option(help="auto, cpu, mps, or cuda")] = "auto",
) -> None:
    """Report actual Python, PyTorch, and accelerator availability."""

    typer.echo(json.dumps(inspect_runtime(device), indent=2))


@app.command("init")
def initialize(
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Create local data, cache, and artifact roots without adding them to Git."""

    paths = ProjectPaths.from_environment(project_root.resolve())
    for path in (paths.data_root, paths.artifact_root, paths.cache_root):
        path.mkdir(parents=True, exist_ok=True)
        typer.echo(f"ready: {path}")
    typer.echo(f"example run: {create_run_directory(paths.artifact_root, 'workspace-check')}")


@data_app.command("download")
def download_data(
    dataset: Annotated[Literal["ucf101", "ui-prmd"], typer.Option()],
    profile: Annotated[Literal["sample", "reduced", "full"], typer.Option()],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Download one deterministic dataset profile."""

    paths = ProjectPaths.from_environment(project_root.resolve())
    if dataset == "ucf101":
        if profile not in ("sample", "full"):
            raise typer.BadParameter("UCF101 profiles are sample or full")
        manifest_path = download_ucf101(paths.data_root, paths.cache_root, profile)
    else:
        if profile != "reduced":
            raise typer.BadParameter("UI-PRMD currently supports only the reduced profile")
        manifest_path = download_ui_prmd(paths.data_root, paths.cache_root)
    typer.echo(f"manifest: {manifest_path}")


@data_app.command("validate")
def validate_data(
    manifest: Annotated[Path, typer.Option(help="Path to manifest.json")],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Verify that every file referenced by a manifest exists."""

    paths = ProjectPaths.from_environment(project_root.resolve())
    result = validate_manifest(manifest, paths.data_root)
    typer.echo(json.dumps(result, indent=2))


@data_app.command("index")
def index_data(
    dataset: Annotated[Literal["ui-prmd"], typer.Option()],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Build canonical sequence arrays and a subject-aware dataset index."""

    paths = ProjectPaths.from_environment(project_root.resolve())
    dataset_root = paths.data_root / "ui_prmd" / "reduced"
    index = prepare_ui_prmd(dataset_root)
    typer.echo(f"sequences: {len(index)}")
    typer.echo(f"index: {dataset_root / 'derived' / 'sequence_index.parquet'}")
    typer.echo(f"validation: {dataset_root / 'derived' / 'validation.json'}")


@data_app.command("split")
def split_data(
    config: Annotated[Path, typer.Option(help="Experiment YAML")] = Path(
        "configs/baseline_ui_prmd.yaml"
    ),
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Create a fixed, completely subject-disjoint UI-PRMD split."""

    experiment = load_config(config, project_root.resolve())
    if experiment.data.dataset != "ui_prmd" or experiment.data.profile != "reduced":
        raise typer.BadParameter("Subject splits currently require the UI-PRMD reduced profile")
    dataset_root = experiment.paths.data_root / "ui_prmd" / "reduced"
    index = pd.read_parquet(dataset_root / "derived" / "sequence_index.parquet")
    split = experiment.subject_split
    result = save_subject_split(
        dataset_root,
        index,
        train_subjects=split.train_subjects,
        validation_subjects=split.validation_subjects,
        test_subjects=split.test_subjects,
    )
    typer.echo(json.dumps(result["manifest"]["split_counts"], indent=2))
    typer.echo(f"split artifacts: {result['output_root']}")


@data_app.command("preprocess")
def preprocess_data(
    config: Annotated[Path, typer.Option(help="Experiment YAML")] = Path(
        "configs/baseline_ui_prmd.yaml"
    ),
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Fit a scaler on training subjects and transform all canonical sequences."""

    experiment = load_config(config, project_root.resolve())
    if experiment.data.dataset != "ui_prmd" or experiment.data.profile != "reduced":
        raise typer.BadParameter("Preprocessing currently requires the UI-PRMD reduced profile")
    dataset_root = experiment.paths.data_root / "ui_prmd" / "reduced"
    split_index = pd.read_parquet(
        dataset_root / "derived" / "splits" / "subject_holdout_v1" / "split_index.parquet"
    )
    result = fit_standardize_sequences(dataset_root, split_index)
    typer.echo(json.dumps(result["validation"], indent=2))
    typer.echo(f"preprocessed artifacts: {result['output_root']}")


@features_app.command("build")
def build_features(
    config: Annotated[Path, typer.Option(help="Experiment YAML")] = Path(
        "configs/baseline_ui_prmd.yaml"
    ),
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Build fixed-length statistical/temporal features from canonical sequences."""

    experiment = load_config(config, project_root.resolve())
    dataset_root = experiment.paths.data_root / "ui_prmd" / "reduced"
    result = build_ui_prmd_features(dataset_root)
    typer.echo(json.dumps(result["validation"], indent=2))
    typer.echo(f"feature artifacts: {result['output_root']}")


@pose_app.command("extract")
def extract_poses(
    config: Annotated[Path, typer.Option(help="Pose experiment YAML")] = Path(
        "configs/pose_ucf101_sample.yaml"
    ),
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Extract a bounded deterministic sample or the full manifest, with resume."""

    experiment = load_config(config, project_root.resolve())
    if experiment.data.dataset != "ucf101" or experiment.data.profile not in ("sample", "full"):
        raise typer.BadParameter("Pose extraction requires UCF101 sample or full")
    model = prepare_pose_model(experiment.paths.cache_root)
    model_path = model.pop("path")
    confidence = experiment.pose.minimum_confidence
    extractor_id = (
        f"mediapipe-{model['mediapipe_version']}-lite-c{confidence:.2f}"
    )
    metadata = {
        **model,
        "extractor_id": extractor_id,
        "minimum_confidence": confidence,
        "running_mode": "VIDEO",
        "num_poses": 1,
        "timestamp_policy": "native_fps_monotonic_ms",
    }
    result = extract_pose_dataset(
        experiment.paths.data_root,
        experiment.data.profile,
        lambda: MediaPipePoseDetector(model_path, confidence),
        metadata,
        progress=typer.echo,
        limit=experiment.pose.max_clips,
    )
    typer.echo(json.dumps({key: str(value) for key, value in result.items()}, indent=2))


@overlays_app.command("export")
def export_overlay(
    run_dir: Annotated[Path, typer.Option(help="Canonical pose output directory")],
    clip: Annotated[str, typer.Option(help="Clip ID from pose_index")],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Render one selected clip from saved landmarks without rerunning inference."""

    paths = ProjectPaths.from_environment(project_root.resolve())
    typer.echo(f"overlay: {export_pose_overlay(paths.data_root, run_dir, clip)}")


@app.command("train")
def train(
    config: Annotated[Path, typer.Option(help="Experiment YAML")] = Path(
        "configs/baseline_ui_prmd.yaml"
    ),
    model: Annotated[
        Literal["all", "majority", "logistic", "temporal-all", "gru", "tcn"],
        typer.Option(),
    ] = "all",
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Train selected baselines and export predictions for every split."""

    experiment = load_config(config, project_root.resolve())
    if model in ("temporal-all", "gru", "tcn"):
        model_names = None if model == "temporal-all" else [model]
        result = train_temporal_models(
            experiment, model_names=model_names, progress=typer.echo
        )
    else:
        model_names = None if model == "all" else [model]
        result = train_baselines(experiment, model_names=model_names)
    typer.echo(json.dumps(result["metrics"], indent=2))
    typer.echo(f"run: {result['run_dir']}")


@app.command("evaluate")
def evaluate(run_dir: Annotated[Path, typer.Option(help="Existing artifact run")]) -> None:
    """Regenerate metrics and plots solely from saved prediction CSV files."""

    metrics = evaluate_run(run_dir)
    typer.echo(json.dumps(metrics, indent=2))
    typer.echo(f"evaluated: {run_dir}")


if __name__ == "__main__":
    app()
