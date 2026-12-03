import json
from pathlib import Path

from rehab_motion.artifacts import create_run_directory, discover_runs, write_json


def test_run_directory_contains_machine_readable_manifest(tmp_path: Path) -> None:
    run_dir = create_run_directory(tmp_path, "UCF101 Sample")

    assert run_dir.parent == tmp_path
    assert (run_dir / "plots").is_dir()
    assert (run_dir / "videos").is_dir()
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "UCF101 Sample"
    assert manifest["status"] == "created"


def test_discover_runs_returns_only_valid_run_directories(tmp_path: Path) -> None:
    run_dir = create_run_directory(tmp_path, "baseline")
    write_json(run_dir / "metrics.json", {"mae": 0.25})
    (tmp_path / "not-a-run").mkdir()

    runs = discover_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0]["name"] == "baseline"
    assert runs[0]["metrics"] == {"mae": 0.25}


def test_run_name_cannot_escape_artifact_root(tmp_path: Path) -> None:
    run_dir = create_run_directory(tmp_path, "../unsafe")

    assert run_dir.is_relative_to(tmp_path)
    assert run_dir.name.startswith("unsafe-")
