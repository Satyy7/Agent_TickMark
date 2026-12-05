from __future__ import annotations

import json
from pathlib import Path

import pytest

from filings_rag.llm.client import HARD_STOP_USD, summarize
from filings_rag.llm.errors import (
    BackendError,
    BudgetExceeded,
    PriceMissing,
    RateLimited,
    RateLimitRetriesExhausted,
    RequestTooLarge,
)
from filings_rag.llm.fake import FakeBackend
from tests.llm.helpers import MODEL, make_client, request, result


def ledger_lines(tmp: Path) -> list[dict[str, object]]:
    path = tmp / "costs.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_live_call_costs_from_api_token_counts(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, FakeBackend(script=[result(1000, 200)]))
    resp = client.chat(request(), run_id="r1")
    # 1000 * $1/M + 200 * $2/M
    assert resp.cost_usd == pytest.approx(0.0014)
    assert not resp.cache_hit
    [entry] = ledger_lines(tmp_path)
    assert entry["run_id"] == "r1"
    assert entry["model"] == MODEL
    assert entry["cache_hit"] is False
    assert entry["input_tokens"] == 1000
    assert entry["output_tokens"] == 200
    assert entry["cost_usd"] == pytest.approx(0.0014)


def test_second_identical_call_is_cache_hit_and_free(tmp_path: Path) -> None:
    client, backend, _ = make_client(tmp_path, FakeBackend(script=[result(content="answer")]))
    first = client.chat(request(), run_id="r1")
    second = client.chat(request(), run_id="r2")
    assert len(backend.calls) == 1
    assert second.cache_hit and second.cost_usd == 0.0
    assert second.content == first.content == "answer"
    assert [e["cache_hit"] for e in ledger_lines(tmp_path)] == [False, True]


def test_cache_persists_across_client_instances(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.chat(request(), run_id="r1")
    client2, backend2, _ = make_client(tmp_path)
    assert client2.chat(request(), run_id="r2").cache_hit
    assert backend2.calls == []


def test_dry_run_never_calls_backend(tmp_path: Path) -> None:
    client, backend, _ = make_client(tmp_path)
    est = client.estimate(request(max_tokens=300))
    assert backend.calls == []
    assert not est.cache_hit
    assert est.max_output_tokens == 300
    assert est.est_max_cost_usd is not None and est.est_max_cost_usd > 0
    assert not (tmp_path / "costs.jsonl").exists()


def test_dry_run_shows_cached_requests_as_free(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.chat(request(), run_id="r1")
    est = client.estimate(request())
    assert est.cache_hit and est.est_max_cost_usd == 0.0


def test_dry_run_price_tbd(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path, pricing={})
    est = client.estimate(request())
    assert est.est_max_cost_usd is None
    assert summarize([est]).est_max_cost_usd is None


def test_summarize_counts_only_cache_misses(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.chat(request("a"), run_id="r1")
    run = summarize([client.estimate(request("a")), client.estimate(request("b"))])
    assert run.requests == 2 and run.cache_hits == 1
    assert run.max_output_tokens == 500


def test_missing_price_refuses_live_call(tmp_path: Path) -> None:
    client, backend, _ = make_client(tmp_path, pricing={})
    with pytest.raises(PriceMissing):
        client.chat(request(), run_id="r1")
    assert backend.calls == []


def test_budget_guard_refuses_call_that_would_pass_hard_stop(tmp_path: Path) -> None:
    # Pre-existing spend just under the stop, written by an "earlier session".
    (tmp_path / "costs.jsonl").write_text(
        json.dumps({"cost_usd": HARD_STOP_USD - 0.0001, "cache_hit": False}) + "\n",
        encoding="utf-8",
    )
    client, backend, _ = make_client(tmp_path)
    with pytest.raises(BudgetExceeded):
        client.chat(request(), run_id="r1")
    assert backend.calls == []


def test_budget_guard_still_allows_cache_hits_at_the_limit(tmp_path: Path) -> None:
    client, _, _ = make_client(tmp_path)
    client.chat(request(), run_id="r1")
    with (tmp_path / "costs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cost_usd": HARD_STOP_USD, "cache_hit": False}) + "\n")
    client2, _, _ = make_client(tmp_path)
    assert client2.chat(request(), run_id="r2").cache_hit


def test_oversized_request_is_refused_before_calling(tmp_path: Path) -> None:
    client, backend, _ = make_client(tmp_path, max_request_tokens=1000)
    with pytest.raises(RequestTooLarge):
        client.chat(request("x" * 3000, max_tokens=500), run_id="r1")
    assert backend.calls == []


def test_429_waits_exactly_retry_after_then_succeeds(tmp_path: Path) -> None:
    backend = FakeBackend(script=[RateLimited(7.5), RateLimited(2.0), result()])
    client, _, clock = make_client(tmp_path, backend)
    resp = client.chat(request(), run_id="r1")
    assert resp.content == "ok"
    assert clock.sleeps == [7.5, 2.0]
    assert len(backend.calls) == 3


def test_429_gives_up_after_three_retries_and_records_failure(tmp_path: Path) -> None:
    backend = FakeBackend(script=[RateLimited(1.0)] * 4 + [result()])
    client, _, clock = make_client(tmp_path, backend)
    with pytest.raises(RateLimitRetriesExhausted):
        client.chat(request(), run_id="r1")
    assert len(backend.calls) == 4  # 1 attempt + 3 retries
    assert clock.sleeps == [1.0, 1.0, 1.0]
    [entry] = ledger_lines(tmp_path)
    assert entry["error"] == "RateLimitRetriesExhausted"
    assert entry["cost_usd"] == 0.0


def test_backend_error_is_recorded_not_retried_and_not_cached(tmp_path: Path) -> None:
    backend = FakeBackend(script=[BackendError("boom"), result(content="later")])
    client, _, _ = make_client(tmp_path, backend)
    with pytest.raises(BackendError):
        client.chat(request(), run_id="r1")
    assert len(backend.calls) == 1
    assert ledger_lines(tmp_path)[0]["error"] == "BackendError"
    assert client.chat(request(), run_id="r2").content == "later"


def test_budget_reservation_released_after_failure(tmp_path: Path) -> None:
    backend = FakeBackend(script=[BackendError("boom")])
    client, _, _ = make_client(tmp_path, backend)
    with pytest.raises(BackendError):
        client.chat(request(), run_id="r1")
    assert client._reserved_usd == 0.0
