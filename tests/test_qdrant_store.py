"""Qdrant store against the client's in-memory mode: no Docker, no network."""

from __future__ import annotations

import numpy as np
import pytest
from qdrant_client import QdrantClient

from filings_rag.ingest.chunk import Chunk
from filings_rag.local_models import EMBED_DIM
from filings_rag.retrieval.qdrant_store import (
    create_collection,
    dense_search,
    point_id,
    upsert_chunks,
)

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


def chunk(i: int) -> Chunk:
    return Chunk(
        f"DOC_2020_10K::fixed510::{i:05d}", "DOC_2020_10K", "DOC", "10k", 2020, i, i, 3, f"t{i}"
    )


def test_upsert_and_search_returns_nearest_chunk_with_payload() -> None:
    client = QdrantClient(":memory:")
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, EMBED_DIM)).astype(np.float32)
    create_collection(client, "c", {"chunking": "fixed510"})
    assert upsert_chunks(client, "c", (chunk(i) for i in range(300)), vectors, batch_size=64) == 300
    [hit] = dense_search(client, "c", vectors[123], limit=1)
    assert hit.payload is not None
    assert hit.payload["chunk_id"] == "DOC_2020_10K::fixed510::00123"
    assert hit.payload["page_start"] == 123


def test_recreating_a_collection_starts_empty() -> None:
    client = QdrantClient(":memory:")
    vectors = np.ones((2, EMBED_DIM), dtype=np.float32)
    create_collection(client, "c", {})
    upsert_chunks(client, "c", [chunk(0), chunk(1)], vectors)
    create_collection(client, "c", {})
    assert client.count("c").count == 0


def test_point_ids_are_deterministic() -> None:
    assert point_id("a") == point_id("a") != point_id("b")
