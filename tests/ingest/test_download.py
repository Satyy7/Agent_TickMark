"""Downloader against a mocked GitHub: no network."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from filings_rag.ingest.download import METADATA_FILES, download_financebench

COMMIT = "abc123" * 6 + "abcd"
FILES = {
    METADATA_FILES[0]: b'{"q": 1}\n',
    METADATA_FILES[1]: b'{"d": 1}\n',
    "pdfs/3M_2018_10K.pdf": b"%PDF-1.4 fake",
    "README.md": b"not wanted",
}


class FakeGitHub:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.raw_requests: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/commits/main"):
            return httpx.Response(200, json={"sha": COMMIT})
        if f"/git/trees/{COMMIT}" in url:
            tree = [{"path": p, "type": "blob", "size": len(b)} for p, b in self.files.items()]
            tree.append({"path": "pdfs", "type": "tree"})
            return httpx.Response(200, json={"tree": tree})
        prefix = f"https://raw.githubusercontent.com/patronus-ai/financebench/{COMMIT}/"
        if url.startswith(prefix):
            self.raw_requests.append(url.removeprefix(prefix))
            return httpx.Response(200, content=self.files[url.removeprefix(prefix)])
        return httpx.Response(404)


def run(dest: Path, github: FakeGitHub, **kw: object) -> dict[str, object]:
    with httpx.Client(transport=httpx.MockTransport(github)) as client:
        return download_financebench(dest, client, workers=1, **kw)  # type: ignore[arg-type]


def test_downloads_metadata_and_pdfs_and_writes_manifest(tmp_path: Path) -> None:
    github = FakeGitHub(FILES)
    manifest = run(tmp_path, github)
    assert manifest["commit"] == COMMIT
    assert set(manifest["files"]) == set(FILES) - {"README.md"}  # type: ignore[call-overload]
    assert (tmp_path / "pdfs" / "3M_2018_10K.pdf").read_bytes() == FILES["pdfs/3M_2018_10K.pdf"]
    on_disk = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert on_disk["files"][METADATA_FILES[0]]["size"] == len(FILES[METADATA_FILES[0]])


def test_rerun_skips_complete_files(tmp_path: Path) -> None:
    run(tmp_path, FakeGitHub(FILES))
    github = FakeGitHub(FILES)
    run(tmp_path, github)
    assert github.raw_requests == []


def test_metadata_only(tmp_path: Path) -> None:
    run(tmp_path, FakeGitHub(FILES), include_pdfs=False)
    assert not (tmp_path / "pdfs").exists()


def test_size_mismatch_fails_and_leaves_no_file(tmp_path: Path) -> None:
    github = FakeGitHub(FILES)
    original = github.__call__

    def truncating(request: httpx.Request) -> httpx.Response:
        response = original(request)
        if "raw.githubusercontent" in str(request.url) and str(request.url).endswith(".pdf"):
            return httpx.Response(200, content=b"short")
        return response

    with (
        httpx.Client(transport=httpx.MockTransport(truncating)) as client,
        pytest.raises(RuntimeError, match="size mismatch"),
    ):
        download_financebench(tmp_path, client, workers=1)
    assert not (tmp_path / "pdfs" / "3M_2018_10K.pdf").exists()


def test_rejects_path_traversal(tmp_path: Path) -> None:
    files = {**FILES, "pdfs/../../evil.pdf": b"x"}
    with pytest.raises(ValueError, match="unsafe path"):
        run(tmp_path, FakeGitHub(files))
