"""Dummy systems that check the evaluation harness itself, at no cost. The oracle returns the gold
answer and gold evidence, so every code-scored metric must come out perfect; the abstainer
refuses everything, so they must all come out zero."""

from __future__ import annotations

from typing import Any

from filings_rag.eval.financebench import Question
from filings_rag.eval.scorers.retrieval import RetrievedChunk
from filings_rag.eval.system import SystemOutput


class OracleSystem:
    name = "dummy-oracle"

    def config(self) -> dict[str, Any]:
        return {"system": self.name}

    def answer(self, question: Question) -> SystemOutput:
        chunks = tuple(
            RetrievedChunk(f"gold-{question.id}-{i}", ev.doc_name, ev.text, ev.page)
            for i, ev in enumerate(question.evidence)
        )
        return SystemOutput(
            answer=question.answer,
            abstained=False,
            citations=tuple(c.chunk_id for c in chunks),
            retrieved=chunks,
        )


class AbstainSystem:
    name = "dummy-abstain"

    def config(self) -> dict[str, Any]:
        return {"system": self.name}

    def answer(self, question: Question) -> SystemOutput:
        return SystemOutput(answer="The filings do not support an answer.", abstained=True)


DUMMY_SYSTEMS = {s.name: s for s in (OracleSystem, AbstainSystem)}
