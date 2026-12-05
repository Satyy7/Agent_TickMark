"""Deterministic fake backend for offline tests and dummy runs. Never touches the network."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from filings_rag.llm.tokens import estimate_input_tokens
from filings_rag.llm.types import BackendResult, ChatRequest, Usage

Responder = Callable[[ChatRequest], BackendResult]


def echo_responder(request: ChatRequest) -> BackendResult:
    """Answers 'FAKE: <last user message>' with token counts from the estimator."""
    last_user = next(
        (m.get("content") for m in reversed(request.messages) if m.get("role") == "user"), ""
    )
    content = f"FAKE: {last_user}"
    return BackendResult(
        content=content,
        tool_calls=[],
        usage=Usage(estimate_input_tokens(request), max(1, len(content) // 4)),
        finish_reason="stop",
        model=request.model,
    )


class FakeBackend:
    """Uses `script` items in order (a BackendResult to return or an Exception to raise),
    then falls back to `responder`. Every request is kept in `calls`."""

    provider = "fake"

    def __init__(
        self,
        responder: Responder = echo_responder,
        script: Sequence[BackendResult | Exception] | None = None,
    ) -> None:
        self._responder = responder
        self._script: list[Any] = list(script or [])
        self.calls: list[ChatRequest] = []

    def complete(self, request: ChatRequest) -> BackendResult:
        self.calls.append(request)
        if self._script:
            item = self._script.pop(0)
            if isinstance(item, Exception):
                raise item
            result: BackendResult = item
            return result
        return self._responder(request)
