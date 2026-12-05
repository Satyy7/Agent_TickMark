"""GroqBackend against a mocked HTTP transport: no network, no real key."""

from __future__ import annotations

import httpx
import pytest

from filings_rag.llm.errors import BackendError, MissingApiKey, RateLimited
from filings_rag.llm.groq_backend import GroqBackend, parse_retry_after
from tests.llm.helpers import request

COMPLETION = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "openai/gpt-oss-20b",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "42"},
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 8, "total_tokens": 128},
}


def backend(handler: httpx.MockTransport) -> GroqBackend:
    return GroqBackend(api_key="test-key", http_client=httpx.Client(transport=handler))


def test_success_maps_usage_and_content() -> None:
    seen: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=COMPLETION)

    r = backend(httpx.MockTransport(handle)).complete(request(max_tokens=64))
    assert r.content == "42"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (120, 8)
    assert b'"max_completion_tokens":64' in seen[0].content.replace(b" ", b"")


def test_429_raises_rate_limited_with_retry_after() -> None:
    def handle(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "3.5"}, json={"error": {}})

    with pytest.raises(RateLimited) as exc:
        backend(httpx.MockTransport(handle)).complete(request())
    assert exc.value.retry_after == 3.5


def test_sdk_does_not_retry_by_itself() -> None:
    calls = 0

    def handle(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"retry-after": "1"}, json={"error": {}})

    with pytest.raises(RateLimited):
        backend(httpx.MockTransport(handle)).complete(request())
    assert calls == 1


def test_server_error_becomes_backend_error_without_key_in_message() -> None:
    def handle(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "oops"}})

    with pytest.raises(BackendError) as exc:
        backend(httpx.MockTransport(handle)).complete(request())
    assert "test-key" not in str(exc.value)


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingApiKey):
        GroqBackend()


@pytest.mark.parametrize(
    ("value", "expected"), [("2", 2.0), ("0.25", 0.25), ("soon", None), ("-1", None)]
)
def test_parse_retry_after(value: str, expected: float | None) -> None:
    assert parse_retry_after({"retry-after": value}) == expected
    assert parse_retry_after({}) is None
