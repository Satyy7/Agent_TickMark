"""Plain data types shared by the LLM client, its backends and the cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]  # OpenAI-style chat message
ToolDef = dict[str, Any]  # OpenAI-style tool definition


@dataclass(frozen=True)
class ChatRequest:
    """Everything that determines an LLM response. All of it goes into the cache key."""

    model: str
    messages: list[Message]
    max_tokens: int
    prompt_version: str
    params: dict[str, Any] = field(default_factory=dict)  # temperature, reasoning_effort, seed...
    tools: list[ToolDef] | None = None
    provider: str = "groq"


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class BackendResult:
    """What a backend returns for one successful call."""

    content: str | None
    tool_calls: list[dict[str, Any]]
    usage: Usage
    finish_reason: str | None
    model: str


@dataclass(frozen=True)
class ChatResponse:
    content: str | None
    tool_calls: list[dict[str, Any]]
    usage: Usage
    finish_reason: str | None
    model: str
    cost_usd: float
    cache_hit: bool
    latency_ms: float
    cache_key: str


@dataclass(frozen=True)
class DryRunEstimate:
    """Upper-bound estimate for one request, made without calling the API."""

    model: str
    cache_hit: bool
    est_input_tokens: int
    max_output_tokens: int
    est_max_cost_usd: float | None  # None when the model's price is not filled in (TBD)
