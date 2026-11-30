"""UI-PRMD reduced-dataset acquisition."""

from pathlib import Path

from rehab_motion.artifacts import write_json
from rehab_motion.data.download import download_file, safe_extract_zip, sha256_file

UI_PRMD_REDUCED_URL = (
    "https://zenodo.org/records/23104965/files/Reduced%20Data.zip?download=1"
)


def download_ui_prmd(data_root: Path, cache_root: Path) -> Path:
    """Download and extract the small positions/angles subset with a file manifest."""

    archive = download_file(
        UI_PRMD_REDUCED_URL,
        cache_root / "downloads" / "ui-prmd-reduced.zip",
    )
    output_root = data_root / "ui_prmd" / "reduced"
    safe_extract_zip(archive, output_root)
    files = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append(
                {
                    "relative_path": str(path.relative_to(data_root)),
                    "sha256": sha256_file(path),
                }
            )
    manifest = {
        "schema_version": 1,
        "dataset": "ui_prmd",
        "profile": "reduced",
        "source_url": UI_PRMD_REDUCED_URL,
        "archive_sha256": sha256_file(archive),
        "split_policy": "subject_independent",
        "file_count": len(files),
        "files": files,
    }
    manifest_path = output_root / "manifest.json"
    write_json(manifest_path, manifest)
    return manifest_path
