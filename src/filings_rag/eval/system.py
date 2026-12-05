"""The interface every system under evaluation implements, from the naive baseline to the agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from filings_rag.eval.financebench import Question
from filings_rag.eval.scorers.retrieval import RetrievedChunk


@dataclass(frozen=True)
class SystemOutput:
    answer: str | None  # None for retrieval-only systems: answer metrics are skipped
    abstained: bool
    citations: tuple[str, ...] = ()
    retrieved: tuple[RetrievedChunk, ...] = ()
    steps: tuple[dict[str, Any], ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hits: int = 0
    llm_calls: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class System(Protocol):
    name: str

    def config(self) -> dict[str, Any]:
        """Everything needed to reproduce this system: settings, model IDs, prompt versions."""
        ...

    def answer(self, question: Question) -> SystemOutput: ...
