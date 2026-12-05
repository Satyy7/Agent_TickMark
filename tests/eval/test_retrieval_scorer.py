from __future__ import annotations

import math

import pytest

from filings_rag.eval.financebench import Evidence
from filings_rag.eval.scorers.retrieval import RetrievedChunk, match_score, score_retrieval

CASH_FLOW = (
    "Consolidated Statement of Cash Flows. Years ended December 31 (Millions). "
    "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420). "
    "Proceeds from sale of PP&E and other assets 262 49 58."
)
LEGAL = (
    "Legal proceedings: the company is a defendant in various lawsuits relating to "
    "product liability, respirator mask and asbestos claims across several jurisdictions."
)
EV_CASH = Evidence("3M_2018_10K", 59, CASH_FLOW, "")
EV_LEGAL = Evidence("3M_2018_10K", 120, LEGAL, "")
FILLER = "Item 1A. Risk factors describing general economic conditions and competition " * 3


def chunk(i: int, text: str, doc: str = "3M_2018_10K") -> RetrievedChunk:
    return RetrievedChunk(f"c{i}", doc, text)


def test_chunk_containing_part_of_evidence_matches() -> None:
    part = CASH_FLOW[:150]
    assert match_score("Table of contents. " + part, CASH_FLOW) >= 80


def test_unrelated_text_does_not_match() -> None:
    assert match_score(FILLER, CASH_FLOW) < 80


def test_tiny_chunks_never_match() -> None:
    assert match_score("(Millions)", CASH_FLOW) == 0.0


def test_relevant_chunk_at_rank_3() -> None:
    chunks = [chunk(1, FILLER), chunk(2, FILLER), chunk(3, CASH_FLOW)]
    s = score_retrieval(chunks, [EV_CASH])
    assert s.recall_at_5 == 1.0
    assert s.mrr == pytest.approx(1 / 3)
    assert s.ndcg_at_10 == pytest.approx(1 / math.log2(4))


def test_same_text_from_wrong_document_is_not_relevant() -> None:
    s = score_retrieval([chunk(1, CASH_FLOW, doc="3M_2017_10K")], [EV_CASH])
    assert (s.recall_at_10, s.mrr) == (0.0, 0.0)


def test_two_evidence_passages_partial_recall() -> None:
    chunks = [chunk(i, FILLER) for i in range(1, 6)] + [chunk(6, LEGAL)]
    s = score_retrieval(chunks, [EV_CASH, EV_LEGAL])
    assert s.recall_at_5 == 0.0
    assert s.recall_at_10 == 0.5
    assert s.mrr == pytest.approx(1 / 6)


def test_one_chunk_covering_near_identical_passages_is_perfect() -> None:
    twin = Evidence("3M_2018_10K", 60, CASH_FLOW, "")
    s = score_retrieval([chunk(1, CASH_FLOW), chunk(2, FILLER)], [EV_CASH, twin])
    assert s.ndcg_at_10 == 1.0


def test_duplicate_hits_earn_gain_once() -> None:
    chunks = [chunk(1, CASH_FLOW), chunk(2, CASH_FLOW)]
    s = score_retrieval(chunks, [EV_CASH, EV_LEGAL])
    ideal = 1 + 1 / math.log2(3)
    assert s.ndcg_at_10 == pytest.approx(1 / ideal)
