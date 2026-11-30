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
from rehab_motion.runtime import RequestedDevice, inspect_runtime

app = typer.Typer(help="Rehab Motion v2 research utilities", no_args_is_help=True)
data_app = typer.Typer(help="Dataset acquisition and validation", no_args_is_help=True)
app.add_typer(data_app, name="data")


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


if __name__ == "__main__":
    app()
