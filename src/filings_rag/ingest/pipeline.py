"""Corpus-level ingest steps used by the CLI: list the PDFs, parse them, and write chunk files
(one JSONL per chunking strategy under data/chunks/)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from filings_rag import paths
from filings_rag.fileio import atomic_write
from filings_rag.ingest.chunk import Chunk, fixed_token_chunks
from filings_rag.ingest.metadata import load_doc_metadata
from filings_rag.ingest.parse_pymupdf import load_parsed
from filings_rag.local_models import embed_tokenizer

STRATEGIES = ("fixed510",)


def pdf_inventory() -> dict[str, tuple[Path, str]]:
    """doc_name -> (pdf path, sha256), from the download manifest."""
    manifest = json.loads(paths.MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        Path(rel).stem: (paths.FINANCEBENCH_DIR / rel, entry["sha256"])
        for rel, entry in manifest["files"].items()
        if rel.startswith("pdfs/")
    }


def chunks_path(strategy: str) -> Path:
    return paths.CHUNKS_DIR / f"{strategy}.jsonl"


def build_chunks(strategy: str) -> Path:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}")
    metadata = load_doc_metadata(paths.DOCUMENTS_PATH, paths.PDF_DIR)
    tokenizer = embed_tokenizer()
    out = chunks_path(strategy)
    with atomic_write(out) as f:
        for doc_name in sorted(pdf_inventory()):
            parsed = load_parsed(paths.PARSED_DIR, doc_name)
            for chunk in fixed_token_chunks(parsed.pages, metadata[doc_name], tokenizer):
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    return out


def read_chunks(strategy: str) -> Iterator[Chunk]:
    with chunks_path(strategy).open(encoding="utf-8") as f:
        for line in f:
            yield Chunk(**json.loads(line))
