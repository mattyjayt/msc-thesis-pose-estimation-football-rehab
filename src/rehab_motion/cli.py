"""Command-line entry points for environment checks and workspace creation."""

import json
from importlib.metadata import version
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
from rehab_motion.dtw import run_dtw_baselines
from rehab_motion.evaluation import evaluate_run
from rehab_motion.features import build_ui_prmd_features
from rehab_motion.kinematics import export_kinematics
from rehab_motion.mediapipe_adapter import MediaPipePoseDetector, prepare_pose_model
from rehab_motion.pairs import assign_source_split
from rehab_motion.pose import extract_pose_dataset
from rehab_motion.pose_overlays import export_pose_overlay
from rehab_motion.runtime import RequestedDevice, inspect_runtime
from rehab_motion.similarity_training import train_similarity_models
from rehab_motion.temporal_training import train_temporal_models
from rehab_motion.training import train_baselines

app = typer.Typer(help="Pose-derived movement similarity research utilities", no_args_is_help=True)
data_app = typer.Typer(help="Dataset acquisition and validation", no_args_is_help=True)
features_app = typer.Typer(help="Deterministic sequence features", no_args_is_help=True)
pose_app = typer.Typer(help="Video-to-pose extraction", no_args_is_help=True)
overlays_app = typer.Typer(help="Selected pose-overlay exports", no_args_is_help=True)
kinematics_app = typer.Typer(help="Pose-derived joint-angle time series", no_args_is_help=True)
similarity_app = typer.Typer(
    help="Transparent video-pair similarity baselines", no_args_is_help=True
)
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(pose_app, name="pose")
app.add_typer(overlays_app, name="overlays")
app.add_typer(kinematics_app, name="kinematics")
app.add_typer(similarity_app, name="similarity")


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


@kinematics_app.command("export")
def export_joint_angles(
    config: Annotated[Path, typer.Option(help="Similarity experiment YAML")],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Convert saved 2D poses to confidence-aware angles and angular velocities."""

    experiment = load_config(config, project_root.resolve())
    extractor_id = (
        f"mediapipe-{version('mediapipe')}-lite-"
        f"c{experiment.pose.minimum_confidence:.2f}"
    )
    pose_root = (
        experiment.paths.data_root
        / "ucf101"
        / experiment.data.profile
        / "derived"
        / "pose"
        / extractor_id
    )
    result = export_kinematics(
        experiment.paths.data_root,
        pose_root,
        visibility_threshold=experiment.similarity.visibility_threshold,
        progress=typer.echo,
    )
    typer.echo(json.dumps(result["validation"], indent=2))


@similarity_app.command("dtw")
def evaluate_dtw(
    config: Annotated[Path, typer.Option(help="Full similarity experiment YAML")],
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Run source-disjoint DTW baselines; no learned model is trained."""

    experiment = load_config(config, project_root.resolve())
    if experiment.data.profile != "full":
        raise typer.BadParameter("Real held-out DTW evaluation requires the full UCF101 profile")
    extractor_id = (
        f"mediapipe-{version('mediapipe')}-lite-"
        f"c{experiment.pose.minimum_confidence:.2f}"
    )
    representation_id = (
        f"angles2d-v1-v{experiment.similarity.visibility_threshold:.2f}"
    )
    kinematics_root = (
        experiment.paths.data_root
        / "ucf101"
        / "full"
        / "derived"
        / "kinematics"
        / f"{extractor_id}-{representation_id}"
    )
    index = pd.read_parquet(kinematics_root / "kinematics_index.parquet")
    settings = experiment.similarity
    split = assign_source_split(
        index,
        train_groups=settings.train_groups,
        validation_groups=settings.validation_groups,
        test_groups=settings.test_groups,
    )
    output_root = kinematics_root / "dtw" / f"window-{settings.dtw_window_fraction:.2f}"
    output_root.mkdir(parents=True, exist_ok=True)
    split.to_parquet(output_root / "source_split_index.parquet", index=False)
    split.to_csv(output_root / "source_split_index.csv", index=False)
    result = run_dtw_baselines(
        experiment.paths.data_root,
        split,
        output_root,
        minimum_coverage=settings.minimum_coverage,
        minimum_frames=settings.minimum_frames,
        window_fraction=settings.dtw_window_fraction,
        progress=typer.echo,
    )
    typer.echo(json.dumps(result["metrics"], indent=2))
    typer.echo(f"DTW artifacts: {output_root}")


@similarity_app.command("train")
def train_similarity(
    config: Annotated[Path, typer.Option(help="Full learned-similarity YAML")],
    dtw_dir: Annotated[Path | None, typer.Option(help="Existing frozen DTW artifacts")] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Learned-model output root")] = None,
    model: Annotated[Literal["all", "gru", "tcn"], typer.Option()] = "all",
    project_root: Annotated[Path, typer.Option(help="Repository root")] = Path("."),
) -> None:
    """Train simple and temporal DTW approximations; select on validation only."""

    experiment = load_config(config, project_root.resolve())
    if experiment.data.profile != "full":
        raise typer.BadParameter("Learned held-out evaluation requires full UCF101 pairs")
    extractor_id = (
        f"mediapipe-{version('mediapipe')}-lite-"
        f"c{experiment.pose.minimum_confidence:.2f}"
    )
    representation_id = (
        f"angles2d-v1-v{experiment.similarity.visibility_threshold:.2f}"
    )
    kinematics_root = (
        experiment.paths.data_root
        / "ucf101"
        / "full"
        / "derived"
        / "kinematics"
        / f"{extractor_id}-{representation_id}"
    )
    settings = experiment.similarity
    dtw_root = dtw_dir or (
        kinematics_root / "dtw" / f"window-{settings.dtw_window_fraction:.2f}"
    )
    output_root = output_dir or (
        kinematics_root
        / "learned"
        / f"window-{settings.dtw_window_fraction:.2f}-seed-{experiment.seed}"
    )
    result = train_similarity_models(
        experiment,
        dtw_root=dtw_root,
        output_root=output_root,
        model_names=None if model == "all" else [model],
        progress=typer.echo,
    )
    typer.echo(json.dumps(result["metrics"], indent=2))
    typer.echo(f"learned-similarity artifacts: {result['output_root']}")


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
