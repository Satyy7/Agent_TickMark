"""M1 retrieval: embed the question, take the nearest chunks from one Qdrant collection. Also
exposed as a retrieval-only system so the ladder's recall rows can be scored at no cost."""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient

from filings_rag.eval.financebench import Question
from filings_rag.eval.scorers.retrieval import RetrievedChunk
from filings_rag.eval.system import SystemOutput
from filings_rag.local_models import EMBED_MODEL
from filings_rag.retrieval.embed import QUERY_INSTRUCTION, embed_query
from filings_rag.retrieval.qdrant_store import connect, dense_search


def collection_name(strategy: str) -> str:
    return f"{strategy}_dense"


class DenseRetriever:
    def __init__(self, strategy: str, client: QdrantClient | None = None) -> None:
        self.strategy = strategy
        self.collection = collection_name(strategy)
        self._client = client or connect()

    def search(self, query: str, limit: int) -> list[RetrievedChunk]:
        points = dense_search(self._client, self.collection, embed_query(query), limit)
        return [
            RetrievedChunk(
                chunk_id=str(p.payload["chunk_id"]),
                doc_name=str(p.payload["doc_name"]),
                text=str(p.payload["text"]),
                page=int(p.payload["page_start"]),
                score=float(p.score),
            )
            for p in points
            if p.payload is not None
        ]


class DenseRetrievalSystem:
    """Retrieval only: returns the top 10 chunks and no answer."""

    def __init__(self, strategy: str = "fixed510", top_k: int = 10) -> None:
        self.name = f"retrieval-dense-{strategy}"
        self._retriever = DenseRetriever(strategy)
        self._top_k = top_k

    def config(self) -> dict[str, Any]:
        return {
            "system": self.name,
            "chunking": self._retriever.strategy,
            "collection": self._retriever.collection,
            "embedding_model": EMBED_MODEL,
            "query_instruction": QUERY_INSTRUCTION,
            "search": "dense",
            "top_k": self._top_k,
        }

    def answer(self, question: Question) -> SystemOutput:
        chunks = self._retriever.search(question.question, self._top_k)
        return SystemOutput(answer=None, abstained=False, retrieved=tuple(chunks))
