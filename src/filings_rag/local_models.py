"""Loads the two local models from MODEL_CACHE_DIR, offline. Nothing here may trigger a download:
a missing model is an error, not a fetch."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from tokenizers import Tokenizer

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_REPO = "Qdrant/bge-base-en-v1.5-onnx-Q"
EMBED_DIM = 768
EMBED_MAX_TOKENS = 512
RERANK_MODEL = "BAAI/bge-reranker-base"


class ModelNotFoundError(RuntimeError):
    pass


def model_cache_dir() -> Path:
    value = os.environ.get("MODEL_CACHE_DIR")
    if not value:
        raise ModelNotFoundError("MODEL_CACHE_DIR is not set (see .env.example)")
    path = Path(value)
    if not path.is_dir():
        raise ModelNotFoundError(f"MODEL_CACHE_DIR does not exist: {path}")
    return path


def snapshot_dir(repo_id: str) -> Path:
    repo_dir = model_cache_dir() / f"models--{repo_id.replace('/', '--')}"
    ref = repo_dir / "refs" / "main"
    if not ref.exists():
        raise ModelNotFoundError(f"{repo_id} not found in {model_cache_dir()}")
    return repo_dir / "snapshots" / ref.read_text(encoding="utf-8").strip()


@cache
def embed_tokenizer() -> Tokenizer:
    """The embedding model's own tokenizer, used to count chunk sizes exactly."""
    tokenizer = Tokenizer.from_file(str(snapshot_dir(EMBED_REPO) / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


@cache
def embedder(threads: int | None = None) -> TextEmbedding:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return TextEmbedding(
        EMBED_MODEL, cache_dir=str(model_cache_dir()), local_files_only=True, threads=threads
    )


@cache
def reranker() -> TextCrossEncoder:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return TextCrossEncoder(RERANK_MODEL, cache_dir=str(model_cache_dir()), local_files_only=True)
