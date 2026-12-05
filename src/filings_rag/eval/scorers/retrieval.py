"""Retrieval metrics against FinanceBench gold evidence. A retrieved chunk is relevant to an
evidence passage when it comes from the same document and one text fuzzy-matches inside the
other, so a chunk holding part of a long evidence table still counts."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from filings_rag.eval.financebench import Evidence

DEFAULT_THRESHOLD = 80.0  # provisional; tuned on dev and recorded in docs/DECISIONS.md
MIN_MATCH_CHARS = 100


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_name: str
    text: str
    page: int | None = None
    score: float | None = None


@dataclass(frozen=True)
class RetrievalScores:
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def match_score(chunk_text: str, evidence_text: str) -> float:
    a, b = normalize(chunk_text), normalize(evidence_text)
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) < min(MIN_MATCH_CHARS, len(longer)):
        return 0.0
    return float(fuzz.partial_ratio(shorter, longer))


def evidence_matches(
    chunks: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[set[int]]:
    """For each chunk in rank order, the indices of the evidence passages it matches."""
    return [
        {
            i
            for i, ev in enumerate(evidence)
            if chunk.doc_name == ev.doc_name and match_score(chunk.text, ev.text) >= threshold
        }
        for chunk in chunks
    ]


def score_retrieval(
    chunks: Sequence[RetrievedChunk],
    evidence: Sequence[Evidence],
    threshold: float = DEFAULT_THRESHOLD,
) -> RetrievalScores:
    if not evidence:
        raise ValueError("question has no gold evidence")
    matches = evidence_matches(chunks[:10], evidence, threshold)
    return RetrievalScores(
        recall_at_5=_recall(matches[:5], len(evidence)),
        recall_at_10=_recall(matches[:10], len(evidence)),
        mrr=next((1 / rank for rank, m in enumerate(matches, 1) if m), 0.0),
        ndcg_at_10=_ndcg(matches[:10], len(evidence)),
    )


def _recall(matches: Sequence[set[int]], n_evidence: int) -> float:
    return len(set().union(*matches)) / n_evidence


def _ndcg(matches: Sequence[set[int]], n_evidence: int) -> float:
    """A chunk's gain is the number of evidence passages it newly covers; capped at 1 because one
    chunk can cover several near-identical passages, which beats the one-per-rank ideal."""
    found: set[int] = set()
    dcg = 0.0
    for rank, m in enumerate(matches, 1):
        dcg += len(m - found) / math.log2(rank + 1)
        found |= m
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(n_evidence, 10) + 1))
    return min(1.0, dcg / ideal)
