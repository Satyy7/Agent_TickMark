"""Real Groq backend via the official SDK. The SDK's own retries are disabled (max_retries=0):
the client owns retry policy (exact retry-after wait, at most 3 retries)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import groq
import httpx

from filings_rag.http import make_http_client
from filings_rag.llm.errors import BackendError, MissingApiKey, RateLimited
from filings_rag.llm.types import BackendResult, ChatRequest, Usage


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class GroqBackend:
    provider = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        http_client: httpx.Client | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise MissingApiKey("GROQ_API_KEY is not set (put it in .env)")
        self._client = groq.Groq(
            api_key=key,
            max_retries=0,
            timeout=timeout_s,
            http_client=http_client or make_http_client(timeout_s),
        )

    def complete(self, request: ChatRequest) -> BackendResult:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "max_completion_tokens": request.max_tokens,
            **request.params,
        }
        if request.tools:
            kwargs["tools"] = request.tools
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except groq.RateLimitError as e:
            raise RateLimited(parse_retry_after(e.response.headers)) from e
        except groq.APIError as e:
            # Never include the request (or key) in the message; status and type only.
            status = getattr(e, "status_code", None)
            raise BackendError(f"groq error status={status}: {type(e).__name__}") from e

        choice = resp.choices[0]
        usage = resp.usage
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        cached = getattr(details, "cached_tokens", 0) or 0
        return BackendResult(
            content=choice.message.content,
            tool_calls=[tc.model_dump() for tc in (choice.message.tool_calls or [])],
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
                cached_input_tokens=int(cached),
            ),
            finish_reason=choice.finish_reason,
            model=resp.model,
        )
