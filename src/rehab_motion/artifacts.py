"""Run manifests and artifact discovery used by scripts and Streamlit."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write stable, human-readable machine artifacts."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def create_run_directory(root: Path, name: str) -> Path:
    """Create a collision-resistant run directory with a standard layout."""

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "run"
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / f"{slug}-{timestamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{slug}-{timestamp}-{suffix}"
        suffix += 1
    for child in (run_dir / "plots", run_dir / "videos", run_dir / "predictions"):
        child.mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "run.json",
        {"name": name, "created_at": datetime.now(UTC).isoformat(), "status": "created"},
    )
    return run_dir


def discover_runs(root: Path) -> list[dict[str, Any]]:
    """Read valid run manifests, ignoring unrelated files and malformed run folders."""

    if not root.exists():
        return []
    runs = []
    for manifest_path in sorted(root.glob("*/run.json"), reverse=True):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metrics_path = manifest_path.parent / "metrics.json"
            metrics = (
                json.loads(metrics_path.read_text(encoding="utf-8"))
                if metrics_path.exists()
                else {}
            )
        except (OSError, json.JSONDecodeError):
            continue
        runs.append({**manifest, "path": str(manifest_path.parent), "metrics": metrics})
    return runs
