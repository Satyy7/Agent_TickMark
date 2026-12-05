"""Qdrant collections: one per index configuration, with a named dense vector, the chunk's
metadata as payload, payload indexes on the filter fields, and the embedding model recorded in
the collection metadata."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from typing import Any

from qdrant_client import QdrantClient, models

from filings_rag.ingest.chunk import Chunk
from filings_rag.local_models import EMBED_DIM, EMBED_MODEL
from filings_rag.retrieval.embed import Vectors

DENSE = "dense"
DEFAULT_URL = "http://localhost:6333"
FILTER_FIELDS = {
    "doc_name": models.PayloadSchemaType.KEYWORD,
    "company": models.PayloadSchemaType.KEYWORD,
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "period": models.PayloadSchemaType.INTEGER,
}
_ID_NAMESPACE = uuid.UUID("5b2f0b6e-6c55-4f0e-9a43-0f3f4c1d9e21")


def connect(url: str | None = None) -> QdrantClient:
    return QdrantClient(url=url or os.environ.get("QDRANT_URL", DEFAULT_URL), timeout=120)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def create_collection(client: QdrantClient, name: str, extra_metadata: dict[str, Any]) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE: models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE)
        },
        metadata={"embedding_model": EMBED_MODEL, **extra_metadata},
    )
    for field, schema in FILTER_FIELDS.items():
        client.create_payload_index(name, field, field_schema=schema)


def upsert_chunks(
    client: QdrantClient,
    name: str,
    chunks: Iterable[Chunk],
    vectors: Vectors,
    *,
    batch_size: int = 256,
    on_batch: Callable[[int], None] | None = None,
) -> int:
    done = 0
    items = iter(chunks)
    while batch := list(islice(items, batch_size)):
        client.upsert(
            name,
            points=[
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector={DENSE: vectors[done + i].tolist()},
                    payload=c.to_dict(),
                )
                for i, c in enumerate(batch)
            ],
            wait=True,
        )
        done += len(batch)
        if on_batch:
            on_batch(done)
    return done


def dense_search(
    client: QdrantClient, name: str, query_vector: Vectors, limit: int
) -> Sequence[models.ScoredPoint]:
    return client.query_points(
        name, query=query_vector.tolist(), using=DENSE, limit=limit, with_payload=True
    ).points
