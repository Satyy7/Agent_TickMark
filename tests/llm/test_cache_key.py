from __future__ import annotations

from typing import Any

import pytest

from filings_rag.llm.cache import cache_key
from tests.llm.helpers import request


def test_same_request_same_key() -> None:
    assert cache_key(request()) == cache_key(request())


def test_param_order_does_not_matter() -> None:
    a = request(params={"temperature": 0, "seed": 1})
    b = request(params={"seed": 1, "temperature": 0})
    assert cache_key(a) == cache_key(b)


@pytest.mark.parametrize(
    "change",
    [
        {"model": "openai/gpt-oss-120b"},
        {"provider": "fake"},
        {"params": {"temperature": 0.5}},
        {"max_tokens": 501},
        {"prompt_version": "test-v2"},
        {"messages": [{"role": "user", "content": "Different question"}]},
        {"tools": [{"type": "function", "function": {"name": "calculate"}}]},
    ],
)
def test_every_field_changes_the_key(change: dict[str, Any]) -> None:
    assert cache_key(request(**change)) != cache_key(request())
