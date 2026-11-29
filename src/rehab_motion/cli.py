"""Command-line entry points for environment checks and workspace creation."""

import json
from pathlib import Path
from typing import Annotated

import typer

from rehab_motion.artifacts import create_run_directory
from rehab_motion.config import ProjectPaths
from rehab_motion.runtime import RequestedDevice, inspect_runtime

app = typer.Typer(help="Rehab Motion v2 research utilities", no_args_is_help=True)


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


if __name__ == "__main__":
    app()
