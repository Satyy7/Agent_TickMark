from __future__ import annotations

from pathlib import Path
from typing import Any

from filings_rag.llm.cache import LLMCache
from filings_rag.llm.client import LLMClient
from filings_rag.llm.fake import FakeBackend
from filings_rag.llm.ledger import Ledger
from filings_rag.llm.pricing import ModelPrice
from filings_rag.llm.ratelimit import ModelLimits, RateLimiter
from filings_rag.llm.types import BackendResult, ChatRequest, Usage

MODEL = "openai/gpt-oss-20b"
# Made-up test prices (NOT Groq's): $1 per 1M input, $2 per 1M output.
PRICE = ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0)
LIMITS = ModelLimits(rpm=30, rpd=1000, tpm=8000, tpd=200_000)


class FakeClock:
    """Time that only moves when someone sleeps."""

    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def request(text: str = "What was revenue?", **overrides: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 500,
        "prompt_version": "test-v1",
        "params": {"temperature": 0},
    }
    fields.update(overrides)
    return ChatRequest(**fields)


def result(
    input_tokens: int = 1000, output_tokens: int = 200, content: str = "ok"
) -> BackendResult:
    return BackendResult(content, [], Usage(input_tokens, output_tokens), "stop", MODEL)


def make_client(
    tmp: Path,
    backend: FakeBackend | None = None,
    *,
    clock: FakeClock | None = None,
    pricing: dict[str, ModelPrice] | None = None,
    limits: ModelLimits = LIMITS,
    max_request_tokens: int = 7500,
) -> tuple[LLMClient, FakeBackend, FakeClock]:
    backend = backend or FakeBackend()
    clock = clock or FakeClock()
    client = LLMClient(
        backend,
        LLMCache(tmp / "llm.sqlite"),
        Ledger(tmp / "costs.jsonl"),
        {MODEL: PRICE} if pricing is None else pricing,
        RateLimiter({MODEL: limits}, clock=clock, sleep=clock.sleep),
        max_request_tokens=max_request_tokens,
        max_concurrency=2,
        clock=clock,
        sleep=clock.sleep,
    )
    return client, backend, clock
