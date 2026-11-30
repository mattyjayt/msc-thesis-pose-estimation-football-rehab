"""Dataset manifest validation."""

import json
from pathlib import Path


def validate_manifest(manifest_path: Path, data_root: Path) -> dict[str, int]:
    """Fail on missing extracted files and return basic manifest counts."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("clips", manifest.get("files", []))
    missing = [
        entry["relative_path"]
        for entry in entries
        if not (data_root / entry["relative_path"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Manifest has {len(missing)} missing files; first: {missing[0]}")
    return {"entries": len(entries), "missing": 0}
