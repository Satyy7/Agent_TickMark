"""Aggregates per-question scores into run metrics with bootstrap 95% CIs, overall and per
FinanceBench question type."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from filings_rag.eval.scorers.stats import bootstrap_ci, percentile

RETRIEVAL_KEYS = ("recall_at_5", "recall_at_10", "mrr", "ndcg_at_10")


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(r)
    metrics = _summarize(records)
    metrics["by_type"] = {t: _summarize(group) for t, group in sorted(by_type.items())}
    return metrics


def _summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    numeric = [r["scores"]["numeric"] for r in records if r["scores"]["numeric"] is not None]
    latencies = [float(r["latency_ms"]) for r in records]
    summary: dict[str, Any] = {
        "n": len(records),
        "retrieval": {
            key: _ci([float(r["scores"]["retrieval"][key]) for r in records])
            for key in RETRIEVAL_KEYS
        },
        "numeric_correct": {
            "n": len(numeric),
            **(_ci([float(s["correct"]) for s in numeric]) if numeric else {}),
            "sign_mismatches": sum(bool(s["sign_mismatch"]) for s in numeric),
        },
        "text_correct": None,  # needs the judge (M5)
        "abstention_rate": _mean([float(r["abstained"]) for r in records]),
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "tokens_per_query": _mean([r["input_tokens"] + r["output_tokens"] for r in records]),
        "cost_usd_total": sum(float(r["cost_usd"]) for r in records),
        "cost_usd_per_query": _mean([float(r["cost_usd"]) for r in records]),
    }
    return summary


def _ci(values: list[float]) -> dict[str, float]:
    ci = bootstrap_ci(values)
    return {"mean": ci.estimate, "ci_low": ci.low, "ci_high": ci.high}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
