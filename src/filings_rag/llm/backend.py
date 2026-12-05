"""The interface every LLM backend implements (Groq for real calls, Fake for tests)."""

from typing import Protocol

from filings_rag.llm.types import BackendResult, ChatRequest


class Backend(Protocol):
    provider: str

    def complete(self, request: ChatRequest) -> BackendResult:
        """Make one call. Raise RateLimited on 429, BackendError on anything else. Never retry."""
        ...
