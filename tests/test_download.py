import ssl
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import certifi
import pytest

from rehab_motion.data.download import download_file, safe_extract_zip, sha256_file


class FakeResponse(BytesIO):
    status = 200

    def __init__(self, content: bytes, content_type: str) -> None:
        super().__init__(content)
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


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


def test_download_rejects_html_error_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "rehab_motion.data.download.urllib.request.urlopen",
        lambda *args, **kwargs: FakeResponse(b"<html>not a dataset</html>", "text/html"),
    )

    with pytest.raises(ValueError, match="HTML"):
        download_file("https://example.org/dataset.rar", tmp_path / "dataset.rar")

    assert not (tmp_path / "dataset.rar").exists()
    assert not (tmp_path / "dataset.rar.part").exists()


def test_download_uses_certifi_trust_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}
    real_create_context = ssl.create_default_context

    def record_context(*, cafile: str) -> ssl.SSLContext:
        observed["cafile"] = cafile
        return real_create_context(cafile=cafile)

    def fake_urlopen(request: object, **kwargs: object) -> FakeResponse:
        observed.update(kwargs)
        return FakeResponse(b"archive", "application/octet-stream")

    monkeypatch.setattr(ssl, "create_default_context", record_context)
    monkeypatch.setattr("rehab_motion.data.download.urllib.request.urlopen", fake_urlopen)

    download_file("https://example.org/dataset.rar", tmp_path / "dataset.rar")

    assert observed["cafile"] == certifi.where()
    assert isinstance(observed["context"], ssl.SSLContext)
