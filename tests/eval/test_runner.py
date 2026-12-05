from __future__ import annotations

import json
from pathlib import Path

import pytest

from filings_rag.eval.dummy import AbstainSystem, OracleSystem
from filings_rag.eval.financebench import Evidence, Question
from filings_rag.eval.runner import SplitLockedError, run_system, save_result, select_questions
from filings_rag.eval.splits import Split
from filings_rag.eval.system import SystemOutput

EVIDENCE_TEXT = (
    "Consolidated Statement of Cash Flows. Purchases of property, plant and equipment "
    "(1,577) (1,373) (1,420). Proceeds from sale of PP&E and other assets 262 49 58."
)


def question(i: int, qtype: str, answer: str) -> Question:
    ev = Evidence("3M_2018_10K", 59, EVIDENCE_TEXT, "")
    return Question(f"q{i}", "3M", "3M_2018_10K", qtype, None, "Q?", answer, "", (ev,))


QUESTIONS = [
    question(1, "metrics-generated", "$1577.00"),
    question(2, "metrics-generated", "16.5%"),
    question(3, "domain-relevant", "Yes. It decreased."),
]


def test_oracle_scores_perfectly() -> None:
    m = run_system(OracleSystem(), QUESTIONS, "dev", run_id="t")["metrics"]
    assert all(v["mean"] == 1.0 for v in m["retrieval"].values())
    assert (m["numeric_correct"]["n"], m["numeric_correct"]["mean"]) == (2, 1.0)
    assert m["abstention_rate"] == 0.0
    assert set(m["by_type"]) == {"metrics-generated", "domain-relevant"}


def test_abstainer_scores_zero_and_counts_numeric_as_wrong() -> None:
    m = run_system(AbstainSystem(), QUESTIONS, "dev", run_id="t")["metrics"]
    assert all(v["mean"] == 0.0 for v in m["retrieval"].values())
    assert (m["numeric_correct"]["n"], m["numeric_correct"]["mean"]) == (2, 0.0)
    assert m["abstention_rate"] == 1.0


class RetrievalOnly:
    name = "retrieval-only"

    def config(self) -> dict[str, object]:
        return {}

    def answer(self, question: Question) -> SystemOutput:
        return SystemOutput(answer=None, abstained=False)


def test_retrieval_only_runs_skip_answer_scores() -> None:
    m = run_system(RetrievalOnly(), QUESTIONS, "dev", run_id="t")["metrics"]
    assert m["numeric_correct"]["n"] == 0


def test_result_file_round_trips(tmp_path: Path) -> None:
    result = run_system(OracleSystem(), QUESTIONS, "dev", run_id="t")
    path = save_result(result, tmp_path)
    saved = json.loads(path.read_text("utf-8"))
    assert saved["system"] == "dummy-oracle"
    assert saved["n_questions"] == 3
    assert saved["questions"][0]["scores"]["numeric"]["correct"] is True
    assert {"run_id", "git_commit", "config", "metrics"} <= set(saved)


def test_test_split_is_locked() -> None:
    split = Split(1, ("q1",), ("q2", "q3"), "sha")
    assert [q.id for q in select_questions(QUESTIONS, split, "dev")] == ["q1"]
    with pytest.raises(SplitLockedError):
        select_questions(QUESTIONS, split, "test")
    assert len(select_questions(QUESTIONS, split, "test", allow_test=True)) == 2
