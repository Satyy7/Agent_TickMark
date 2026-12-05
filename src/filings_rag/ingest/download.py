"""Downloads the FinanceBench open-source sample (questions, document info, PDFs) from GitHub at a
pinned commit. Writes a manifest with each file's size and SHA-256; complete files are skipped on
re-runs, so an interrupted download resumes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

REPO = "patronus-ai/financebench"
API_URL = f"https://api.github.com/repos/{REPO}"
RAW_URL = "https://raw.githubusercontent.com/" + REPO + "/{commit}/{path}"
METADATA_FILES = (
    "data/financebench_open_source.jsonl",
    "data/financebench_document_information.jsonl",
)
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int


def resolve_commit(client: httpx.Client, ref: str) -> str:
    response = client.get(f"{API_URL}/commits/{ref}")
    response.raise_for_status()
    sha: str = response.json()["sha"]
    return sha


def list_remote_files(client: httpx.Client, commit: str, include_pdfs: bool) -> list[RemoteFile]:
    response = client.get(f"{API_URL}/git/trees/{commit}", params={"recursive": "1"})
    response.raise_for_status()
    files = []
    for entry in response.json()["tree"]:
        path = entry["path"]
        if entry["type"] != "blob":
            continue
        is_pdf = path.startswith("pdfs/") and path.lower().endswith(".pdf")
        if path in METADATA_FILES or (include_pdfs and is_pdf):
            files.append(RemoteFile(_safe_relative(path), int(entry["size"])))
    missing = set(METADATA_FILES) - {f.path for f in files}
    if missing:
        raise RuntimeError(f"expected files not found in {REPO}@{commit}: {sorted(missing)}")
    return sorted(files, key=lambda f: f.path)


def download_financebench(
    dest: Path,
    client: httpx.Client,
    *,
    ref: str | None = None,
    include_pdfs: bool = True,
    workers: int = 4,
    on_file: Callable[[str, bool], None] | None = None,
) -> dict[str, Any]:
    """Download into `dest` and return the manifest. Reuses the manifest's commit unless `ref` is
    given, so repeated runs fetch the same data."""
    manifest_path = dest / MANIFEST_NAME
    previous = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    commit = previous["commit"] if previous and not ref else resolve_commit(client, ref or "main")
    remote = list_remote_files(client, commit, include_pdfs)

    def fetch(file: RemoteFile) -> tuple[str, dict[str, Any]]:
        target = dest / file.path
        skipped = target.exists() and target.stat().st_size == file.size
        if not skipped:
            _download_file(client, RAW_URL.format(commit=commit, path=file.path), target, file)
        if on_file:
            on_file(file.path, skipped)
        return file.path, {"size": file.size, "sha256": _sha256(target)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = dict(pool.map(fetch, remote))

    manifest = {
        "repo": REPO,
        "commit": commit,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": entries,
    }
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _download_file(client: httpx.Client, url: str, target: Path, file: RemoteFile) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        with partial.open("wb") as out:
            for chunk in response.iter_bytes():
                out.write(chunk)
    if partial.stat().st_size != file.size:
        partial.unlink()
        raise RuntimeError(f"size mismatch for {file.path}")
    partial.replace(target)


def _safe_relative(path: str) -> str:
    parts = PurePosixPath(path).parts
    if PurePosixPath(path).is_absolute() or ".." in parts:
        raise ValueError(f"unsafe path from remote listing: {path!r}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
