"""Dense embeddings with the local bge-base model. Passage vectors for a chunk file are saved in
parts under data/embeddings/<strategy>/ (row i = line i of the chunk file). Parts are tied to the
chunk file's SHA-256: an interrupted run resumes, a rebuilt chunk file starts over."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from filings_rag import paths
from filings_rag.fileio import atomic_save_npy, atomic_write_text
from filings_rag.ingest.pipeline import chunks_path, read_chunks
from filings_rag.local_models import EMBED_DIM, EMBED_MODEL, embedder

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
PART_SIZE = 1_000

Vectors = NDArray[np.float32]


def embed_passages(texts: list[str], batch_size: int = 32) -> Vectors:
    return np.asarray(list(embedder().embed(texts, batch_size=batch_size)), dtype=np.float32)


def embed_query(text: str) -> Vectors:
    return np.asarray(embed_passages([QUERY_INSTRUCTION + text])[0], dtype=np.float32)


def embeddings_dir(strategy: str) -> Path:
    return paths.DATA_DIR / "embeddings" / strategy


def build_embeddings(
    strategy: str, *, limit: int | None = None, on_part: Callable[[int, int], None] | None = None
) -> Path:
    """Embed the chunks of `strategy` (only the first `limit`, if given) and return the folder."""
    out = embeddings_dir(strategy)
    source = {
        "model": EMBED_MODEL,
        "dim": EMBED_DIM,
        "chunks_sha256": _sha256(chunks_path(strategy)),
    }
    source_path = out / "source.json"
    if source_path.exists() and json.loads(source_path.read_text("utf-8")) != source:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(source_path, json.dumps(source, indent=2))

    texts = (c.text for c in islice(read_chunks(strategy), limit))
    total = 0
    for i, part in enumerate(_batched(texts, PART_SIZE)):
        part_path = out / f"part-{i:05d}.npy"
        if not part_path.exists() or np.load(part_path, mmap_mode="r").shape[0] != len(part):
            atomic_save_npy(part_path, embed_passages(part))
        total += len(part)
        if on_part:
            on_part(i, total)
    return out


def load_embeddings(strategy: str, expected_rows: int) -> Vectors:
    parts = sorted(embeddings_dir(strategy).glob("part-*.npy"))
    vectors = np.concatenate([np.load(p) for p in parts]).astype(np.float32, copy=False)
    if vectors.shape != (expected_rows, EMBED_DIM):
        raise ValueError(f"embeddings {vectors.shape} do not match {expected_rows} chunks")
    return vectors


def _batched(items: Iterator[str], size: int) -> Iterator[list[str]]:
    while batch := list(islice(items, size)):
        yield batch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
