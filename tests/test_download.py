from pathlib import Path
from zipfile import ZipFile

import pytest

from rehab_motion.data.download import safe_extract_zip, sha256_file


def test_safe_zip_extraction_and_hash(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("folder/sample.txt", "rehab")
    destination = tmp_path / "output"

    safe_extract_zip(archive, destination)

    assert (destination / "folder" / "sample.txt").read_text(encoding="utf-8") == "rehab"
    assert len(sha256_file(archive)) == 64


def test_zip_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as zip_file:
        zip_file.writestr("../outside.txt", "unsafe")

    with pytest.raises(ValueError, match="unsafe archive path"):
        safe_extract_zip(archive, tmp_path / "output")
