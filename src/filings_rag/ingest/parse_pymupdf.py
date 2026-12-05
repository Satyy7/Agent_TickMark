"""Baseline parser: plain text per page with PyMuPDF. Output is cached per document under
data/parsed/pymupdf/ and keyed by the PDF's SHA-256, so unchanged files are never re-parsed."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from filings_rag.fileio import atomic_write_text

PARSER = "pymupdf"


@dataclass(frozen=True)
class ParsedDoc:
    doc_name: str
    source_sha256: str
    pages: list[str]  # index = 0-based page number in the PDF


def parse_pdf(pdf_path: Path) -> list[str]:
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def cache_path(parsed_dir: Path, doc_name: str) -> Path:
    return parsed_dir / PARSER / f"{doc_name}.json"


def load_parsed(parsed_dir: Path, doc_name: str) -> ParsedDoc:
    data = json.loads(cache_path(parsed_dir, doc_name).read_text(encoding="utf-8"))
    return ParsedDoc(data["doc_name"], data["source_sha256"], data["pages"])


def is_cached(parsed_dir: Path, doc_name: str, sha256: str) -> bool:
    path = cache_path(parsed_dir, doc_name)
    if not path.exists():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8"))["source_sha256"] == sha256)


def parse_corpus(
    pdfs: dict[str, tuple[Path, str]],
    parsed_dir: Path,
    *,
    workers: int = 6,
    on_done: Callable[[str, bool], None] | None = None,
) -> None:
    """`pdfs` maps doc_name -> (pdf path, sha256). Parses only what is missing or changed."""
    todo = {n: v for n, v in pdfs.items() if not is_cached(parsed_dir, n, v[1])}
    for name in sorted(set(pdfs) - set(todo)):
        if on_done:
            on_done(name, True)
    (parsed_dir / PARSER).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(parse_pdf, path): name for name, (path, _) in todo.items()}
        for future in as_completed(futures):
            name = futures[future]
            payload = {
                "doc_name": name,
                "source_sha256": todo[name][1],
                "parser": PARSER,
                "parser_version": pymupdf.VersionBind,
                "pages": future.result(),
            }
            atomic_write_text(cache_path(parsed_dir, name), json.dumps(payload))
            if on_done:
                on_done(name, False)
