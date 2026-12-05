"""Runs a system over a frozen split, scores every answer, and writes one JSON file per run to
eval/results/. Every reported number is later rebuilt from these files."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filings_rag import paths
from filings_rag.eval.financebench import Question
from filings_rag.eval.metrics import aggregate
from filings_rag.eval.scorers.numeric import score_numeric
from filings_rag.eval.scorers.retrieval import score_retrieval
from filings_rag.eval.splits import Split
from filings_rag.eval.system import System, SystemOutput
from filings_rag.llm.client import new_run_id

SCHEMA_VERSION = 1


class SplitLockedError(RuntimeError):
    """The test split is only run in M7, and only on purpose."""


def select_questions(
    questions: list[Question], split: Split, name: str, *, allow_test: bool = False
) -> list[Question]:
    if name == "test" and not allow_test:
        raise SplitLockedError("the test split is reserved for M7; pass allow_test to run it")
    ids = {"dev": split.dev, "test": split.test}[name]
    by_id = {q.id: q for q in questions}
    return [by_id[i] for i in ids]


def run_system(
    system: System, questions: list[Question], split_name: str, *, run_id: str | None = None
) -> dict[str, Any]:
    run_id = run_id or new_run_id()
    records = []
    for q in questions:
        start = time.perf_counter()
        output = system.answer(q)
        latency_ms = (time.perf_counter() - start) * 1000
        records.append(_score_question(q, output, latency_ms))

    commit, dirty = _git_state()
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "system": system.name,
        "config": system.config(),
        "split": split_name,
        "n_questions": len(records),
        "metrics": aggregate(records),
        "questions": records,
    }


def save_result(result: dict[str, Any], results_dir: Path = paths.RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{result['run_id']}_{result['system']}_{result['split']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _score_question(q: Question, out: SystemOutput, latency_ms: float) -> dict[str, Any]:
    numeric = (
        None if out.answer is None else score_numeric(q.answer, "" if out.abstained else out.answer)
    )
    retrieval = score_retrieval(out.retrieved, q.evidence)
    return {
        "id": q.id,
        "question_type": q.question_type,
        "question": q.question,
        "gold_answer": q.answer,
        "answer": out.answer,
        "abstained": out.abstained,
        "citations": list(out.citations),
        "retrieved": [asdict(c) for c in out.retrieved],
        "steps": list(out.steps),
        "scores": {
            "numeric": None if numeric is None else asdict(numeric),
            "retrieval": asdict(retrieval),
        },
        "latency_ms": round(latency_ms, 1),
        "input_tokens": out.input_tokens,
        "output_tokens": out.output_tokens,
        "cost_usd": out.cost_usd,
        "llm_calls": out.llm_calls,
        "cache_hits": out.cache_hits,
    }


def _git_state() -> tuple[str | None, bool]:
    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return None, True
    return commit, dirty


def _git(*args: str) -> str:
    return subprocess.run(  # noqa: S603 - fixed git arguments, no user input
        ["git", *args],  # noqa: S607
        cwd=paths.ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
