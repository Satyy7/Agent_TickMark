"""The only way the project talks to an LLM.

Every call goes through, in order:
  1. cache lookup        -- a hit costs $0 and is logged as such;
  2. price check         -- no price in config/pricing.yaml means no live call;
  3. size check          -- estimated input + max output must fit max_request_tokens;
  4. budget guard        -- refuse if spent + in-flight worst cases + this worst case > $9.00;
  5. rate limiter        -- wait for minute limits, stop on day limits;
  6. backend call        -- on 429 wait exactly retry-after, at most 3 retries; no fallback;
  7. ledger + cache      -- cost from the API's real token counts.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filings_rag import paths
from filings_rag.llm.backend import Backend
from filings_rag.llm.cache import LLMCache, cache_key
from filings_rag.llm.errors import (
    BudgetExceeded,
    LLMError,
    PriceMissing,
    RateLimited,
    RateLimitRetriesExhausted,
    RequestTooLarge,
)
from filings_rag.llm.ledger import Ledger
from filings_rag.llm.pricing import ModelPrice, cost_usd, load_pricing
from filings_rag.llm.ratelimit import DAY, RateLimiter, load_limits
from filings_rag.llm.tokens import estimate_input_tokens
from filings_rag.llm.types import BackendResult, ChatRequest, ChatResponse, DryRunEstimate, Usage

HARD_STOP_USD = 9.00  # fixed by the project rules; deliberately not configurable
MAX_RETRIES = 3
DEFAULT_RETRY_AFTER_S = 60.0  # only used if a 429 arrives without a retry-after header


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


@dataclass(frozen=True)
class RunEstimate:
    requests: int
    cache_hits: int
    est_input_tokens: int
    max_output_tokens: int
    est_max_cost_usd: float | None  # None if any uncached request's price is TBD


def summarize(estimates: list[DryRunEstimate]) -> RunEstimate:
    misses = [e for e in estimates if not e.cache_hit]
    costs = [e.est_max_cost_usd for e in misses]
    return RunEstimate(
        requests=len(estimates),
        cache_hits=len(estimates) - len(misses),
        est_input_tokens=sum(e.est_input_tokens for e in misses),
        max_output_tokens=sum(e.max_output_tokens for e in misses),
        est_max_cost_usd=None if any(c is None for c in costs) else sum(c or 0.0 for c in costs),
    )


class LLMClient:
    def __init__(
        self,
        backend: Backend,
        cache: LLMCache,
        ledger: Ledger,
        pricing: dict[str, ModelPrice],
        limiter: RateLimiter,
        *,
        max_request_tokens: int,
        max_concurrency: int,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._backend = backend
        self._cache = cache
        self._ledger = ledger
        self._pricing = pricing
        self._limiter = limiter
        self._max_request_tokens = max_request_tokens
        self._semaphore = threading.BoundedSemaphore(max_concurrency)
        self._clock = clock
        self._sleep = sleep
        self._budget_lock = threading.Lock()
        self._reserved_usd = 0.0
        self._seed_limiter_from_ledger()

    @classmethod
    def from_config(
        cls,
        backend: Backend,
        *,
        config_dir: Path = paths.CONFIG_DIR,
        cache_path: Path = paths.LLM_CACHE_PATH,
        ledger_path: Path = paths.LEDGER_PATH,
    ) -> LLMClient:
        limits = load_limits(config_dir / "limits.yaml")
        return cls(
            backend,
            LLMCache(cache_path),
            Ledger(ledger_path),
            load_pricing(config_dir / "pricing.yaml"),
            RateLimiter(limits.models),
            max_request_tokens=limits.max_request_tokens,
            max_concurrency=limits.max_concurrency,
        )

    # -- public API ---------------------------------------------------------------

    def total_spend(self) -> float:
        return self._ledger.total_spend()

    def estimate(self, request: ChatRequest) -> DryRunEstimate:
        """Dry run: count tokens and estimate the worst-case cost. Never calls the API."""
        hit = self._cache.contains(cache_key(self._bind(request)))
        est_in = estimate_input_tokens(request)
        price = self._pricing.get(request.model)
        if hit:
            cost: float | None = 0.0
        elif price is None:
            cost = None
        else:
            cost = cost_usd(price, Usage(est_in, request.max_tokens))
        return DryRunEstimate(request.model, hit, est_in, request.max_tokens, cost)

    def chat(self, request: ChatRequest, *, run_id: str) -> ChatResponse:
        request = self._bind(request)
        key = cache_key(request)
        start = self._clock()

        cached = self._cache.get(key)
        if cached is not None:
            latency = self._ms_since(start)
            self._log(request, run_id, cached.usage, 0.0, cache_hit=True, latency_ms=latency)
            return self._response(cached, key, cost=0.0, cache_hit=True, latency_ms=latency)

        price = self._pricing.get(request.model)
        if price is None:
            raise PriceMissing(
                f"no price for {request.model} in config/pricing.yaml; refusing live call"
            )
        est_in = estimate_input_tokens(request)
        reserve_tokens = est_in + request.max_tokens
        if reserve_tokens > self._max_request_tokens:
            raise RequestTooLarge(
                f"~{est_in} input + {request.max_tokens} max output tokens exceeds "
                f"max_request_tokens={self._max_request_tokens}"
            )
        worst = cost_usd(price, Usage(est_in, request.max_tokens))
        self._reserve_budget(worst)
        try:
            try:
                with self._semaphore:
                    result = self._call_with_retries(request, reserve_tokens)
            except LLMError as e:
                self._log(
                    request,
                    run_id,
                    Usage(0, 0),
                    0.0,
                    cache_hit=False,
                    latency_ms=self._ms_since(start),
                    error=type(e).__name__,
                )
                raise
            cost = cost_usd(price, result.usage)
            latency = self._ms_since(start)
            self._log(request, run_id, result.usage, cost, cache_hit=False, latency_ms=latency)
            self._cache.put(key, request, result)
        finally:
            with self._budget_lock:
                self._reserved_usd -= worst
        return self._response(result, key, cost=cost, cache_hit=False, latency_ms=latency)

    # -- internals ----------------------------------------------------------------

    def _bind(self, request: ChatRequest) -> ChatRequest:
        """Stamp the backend's provider on the request, so fake and real answers never share
        a cache key."""
        if request.provider == self._backend.provider:
            return request
        return ChatRequest(
            model=request.model,
            messages=request.messages,
            max_tokens=request.max_tokens,
            prompt_version=request.prompt_version,
            params=request.params,
            tools=request.tools,
            provider=self._backend.provider,
        )

    def _reserve_budget(self, worst_case_usd: float) -> None:
        with self._budget_lock:
            committed = self._ledger.total_spend() + self._reserved_usd
            if committed + worst_case_usd > HARD_STOP_USD:
                raise BudgetExceeded(
                    f"spent+in-flight ${committed:.4f} + this call up to ${worst_case_usd:.4f} "
                    f"would pass the ${HARD_STOP_USD:.2f} hard stop"
                )
            self._reserved_usd += worst_case_usd

    def _call_with_retries(self, request: ChatRequest, reserve_tokens: int) -> BackendResult:
        retries = 0
        while True:
            reservation = self._limiter.acquire(request.model, reserve_tokens)
            try:
                result = self._backend.complete(request)
            except RateLimited as e:
                # The reservation stays counted: a rejected request may still count upstream.
                if retries >= MAX_RETRIES:
                    raise RateLimitRetriesExhausted(
                        f"{request.model}: still rate limited after {MAX_RETRIES} retries"
                    ) from e
                retries += 1
                self._sleep(e.retry_after if e.retry_after is not None else DEFAULT_RETRY_AFTER_S)
                continue
            self._limiter.settle(reservation, result.usage.total)
            return result

    def _seed_limiter_from_ledger(self) -> None:
        cutoff = self._clock() - DAY
        for e in self._ledger.entries():
            if e.get("cache_hit") or e.get("error") or e.get("provider") != self._backend.provider:
                continue
            if float(e.get("epoch", 0)) > cutoff:
                tokens = int(e.get("input_tokens", 0)) + int(e.get("output_tokens", 0))
                self._limiter.seed(str(e["model"]), float(e["epoch"]), tokens)

    def _log(
        self,
        request: ChatRequest,
        run_id: str,
        usage: Usage,
        cost: float,
        *,
        cache_hit: bool,
        latency_ms: float,
        error: str | None = None,
    ) -> None:
        now = self._clock()
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(now, UTC).isoformat(),
            "epoch": now,
            "run_id": run_id,
            "provider": request.provider,
            "model": request.model,
            "prompt_version": request.prompt_version,
            "cache_hit": cache_hit,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "cost_usd": cost,
            "latency_ms": round(latency_ms, 1),
            "error": error,
        }
        self._ledger.append(entry)

    def _ms_since(self, start: float) -> float:
        return (self._clock() - start) * 1000

    @staticmethod
    def _response(
        r: BackendResult, key: str, *, cost: float, cache_hit: bool, latency_ms: float
    ) -> ChatResponse:
        return ChatResponse(
            content=r.content,
            tool_calls=r.tool_calls,
            usage=r.usage,
            finish_reason=r.finish_reason,
            model=r.model,
            cost_usd=cost,
            cache_hit=cache_hit,
            latency_ms=latency_ms,
            cache_key=key,
        )
