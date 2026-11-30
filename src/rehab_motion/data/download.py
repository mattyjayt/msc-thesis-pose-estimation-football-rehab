"""Safe, resumable downloads and archive helpers."""

from __future__ import annotations

import hashlib
import shutil
import ssl
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import certifi


def sha256_file(path: Path) -> str:
    """Hash a file without loading the full object into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, timeout: int = 60) -> Path:
    """Download atomically, resuming a partial file when the server supports ranges."""

    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type.startswith("text/html"):
            raise ValueError(f"Download returned an HTML page instead of a dataset: {url}")
        resumed = response.status == 206 and offset > 0
        mode = "ab" if resumed else "wb"
        with partial.open(mode) as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(destination)
    return destination


def safe_extract_zip(archive_path: Path, destination: Path) -> None:
    """Extract only members that remain inside the requested destination."""

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Refusing unsafe archive path: {member.filename}")
        archive.extractall(destination)
