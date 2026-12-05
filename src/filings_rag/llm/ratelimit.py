"""Client-side pacing so we stay under the provider's limits instead of reacting to 429s.

Tracks requests and tokens per model over a rolling 60 s window (RPM/TPM) and a rolling
24 h window (RPD/TPD). Minute limits make the caller wait; day limits raise, because a
run should stop and resume from the cache later rather than sleep for hours.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from filings_rag.llm.errors import ConfigError, DailyLimitReached, RequestTooLarge

MINUTE = 60.0
DAY = 86_400.0


@dataclass(frozen=True)
class ModelLimits:
    rpm: int
    rpd: int
    tpm: int
    tpd: int


@dataclass(frozen=True)
class LimitsConfig:
    max_concurrency: int
    max_request_tokens: int
    models: dict[str, ModelLimits]


def load_limits(path: Path) -> LimitsConfig:
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        models = {m: ModelLimits(**v) for m, v in (data.get("models") or {}).items()}
        return LimitsConfig(
            max_concurrency=int(data["max_concurrency"]),
            max_request_tokens=int(data["max_request_tokens"]),
            models=models,
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"malformed {path.name}: {e}") from e


class _Event:
    __slots__ = ("tokens", "ts")

    def __init__(self, ts: float, tokens: int) -> None:
        self.ts = ts
        self.tokens = tokens


class RateLimiter:
    def __init__(
        self,
        limits: dict[str, ModelLimits],
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limits = limits
        self._clock = clock
        self._sleep = sleep
        self._events: dict[str, list[_Event]] = {}
        self._lock = threading.Lock()

    def seed(self, model: str, ts: float, tokens: int) -> None:
        """Record usage from earlier processes (read from the ledger) so day limits hold."""
        with self._lock:
            self._events.setdefault(model, []).append(_Event(ts, tokens))

    def acquire(self, model: str, tokens: int) -> _Event:
        """Block until a request of `tokens` fits; reserve it and return the reservation."""
        lim = self._limits.get(model)
        if lim is None:
            raise ConfigError(f"no rate limits configured for {model} in config/limits.yaml")
        if tokens > lim.tpm:
            raise RequestTooLarge(f"{tokens} tokens exceeds {model}'s {lim.tpm} tokens/minute")
        while True:
            with self._lock:
                now = self._clock()
                events = [e for e in self._events.get(model, []) if e.ts > now - DAY]
                self._events[model] = events
                if len(events) + 1 > lim.rpd or sum(e.tokens for e in events) + tokens > lim.tpd:
                    raise DailyLimitReached(f"{model}: daily request or token limit reached")
                minute = [e for e in events if e.ts > now - MINUTE]
                if len(minute) + 1 <= lim.rpm and sum(e.tokens for e in minute) + tokens <= lim.tpm:
                    event = _Event(now, tokens)
                    events.append(event)
                    return event
                wait = minute[0].ts + MINUTE - now
            self._sleep(max(wait, 0.01))

    def settle(self, event: _Event, actual_tokens: int) -> None:
        """Replace a reservation's estimate with the tokens the API actually reported."""
        with self._lock:
            event.tokens = actual_tokens
