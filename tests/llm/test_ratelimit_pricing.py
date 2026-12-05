from __future__ import annotations

from pathlib import Path

import pytest

from filings_rag.llm.errors import ConfigError, DailyLimitReached, RequestTooLarge
from filings_rag.llm.pricing import ModelPrice, cost_usd, load_pricing
from filings_rag.llm.ratelimit import ModelLimits, RateLimiter, load_limits
from filings_rag.llm.types import Usage
from filings_rag.paths import CONFIG_DIR
from tests.llm.helpers import MODEL, FakeClock


def limiter(clock: FakeClock, **kw: int) -> RateLimiter:
    lim = {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200_000, **kw}
    return RateLimiter({MODEL: ModelLimits(**lim)}, clock=clock, sleep=clock.sleep)


def test_waits_when_tokens_per_minute_would_be_exceeded() -> None:
    clock = FakeClock()
    rl = limiter(clock)
    rl.acquire(MODEL, 5000)
    clock.now += 10
    rl.acquire(MODEL, 5000)  # 10000 > 8000 within the minute -> wait until first expires
    assert clock.sleeps == [pytest.approx(50.0)]


def test_settle_frees_overestimated_tokens() -> None:
    clock = FakeClock()
    rl = limiter(clock)
    ev = rl.acquire(MODEL, 7000)
    rl.settle(ev, 1000)
    rl.acquire(MODEL, 6000)
    assert clock.sleeps == []


def test_waits_on_requests_per_minute() -> None:
    clock = FakeClock()
    rl = limiter(clock, rpm=2)
    rl.acquire(MODEL, 1)
    rl.acquire(MODEL, 1)
    rl.acquire(MODEL, 1)
    assert clock.sleeps == [pytest.approx(60.0)]


def test_daily_limit_raises_instead_of_sleeping() -> None:
    clock = FakeClock()
    rl = limiter(clock, tpd=10_000)
    rl.seed(MODEL, clock.now - 3600, 9_000)  # used earlier today by another process
    with pytest.raises(DailyLimitReached):
        rl.acquire(MODEL, 2_000)
    assert clock.sleeps == []


def test_request_bigger_than_tpm_is_refused() -> None:
    with pytest.raises(RequestTooLarge):
        limiter(FakeClock()).acquire(MODEL, 8001)


def test_unknown_model_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        limiter(FakeClock()).acquire("some/other-model", 10)


def test_cost_with_cached_input_discount() -> None:
    price = ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0, cached_input_per_mtok=0.5)
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, cached_input_tokens=400_000)
    assert cost_usd(price, usage) == pytest.approx(0.6 + 0.2 + 2.0)


def test_cost_without_cached_price_charges_full_input() -> None:
    price = ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0)
    usage = Usage(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=400_000)
    assert cost_usd(price, usage) == pytest.approx(1.0)


def test_null_prices_are_skipped(tmp_path: Path) -> None:
    p = tmp_path / "pricing.yaml"
    p.write_text(
        "models:\n"
        "  a: {input_per_mtok: null, output_per_mtok: null}\n"
        "  b: {input_per_mtok: 0.1, output_per_mtok: 0.5}\n",
        encoding="utf-8",
    )
    assert set(load_pricing(p)) == {"b"}


def test_negative_price_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "pricing.yaml"
    p.write_text("models:\n  a: {input_per_mtok: -1, output_per_mtok: 0.5}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_pricing(p)


def test_repo_config_files_parse() -> None:
    limits = load_limits(CONFIG_DIR / "limits.yaml")
    assert limits.models[MODEL].tpm == 8000
    assert limits.max_request_tokens < limits.models[MODEL].tpm
    load_pricing(CONFIG_DIR / "pricing.yaml")
