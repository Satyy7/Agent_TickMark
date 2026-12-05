from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from filings_rag.eval.financebench import Question, load_questions
from filings_rag.eval.splits import load_split, make_split, save_split

TYPES = ("domain-relevant", "metrics-generated", "novel-generated")


def row(i: int, qtype: str) -> dict[str, object]:
    return {
        "financebench_id": f"financebench_id_{i:05d}",
        "company": "3M",
        "doc_name": "3M_2018_10K",
        "question_type": qtype,
        "question_reasoning": None,
        "question": f"Question {i}?",
        "answer": "$1577.00",
        "justification": "",
        "evidence": [
            {
                "evidence_text": "Purchases of property",
                "doc_name": "3M_2018_10K",
                "evidence_page_num": "59",
                "evidence_text_full_page": "full page",
            }
        ],
    }


@pytest.fixture
def questions(tmp_path: Path) -> list[Question]:
    path = tmp_path / "q.jsonl"
    rows = [row(i, TYPES[i % 3]) for i in range(150)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return load_questions(path)


def test_loader_parses_evidence(questions: list[Question]) -> None:
    q = questions[0]
    assert q.evidence[0].page == 59
    assert q.question_reasoning is None


def test_split_sizes_and_stratification(questions: list[Question]) -> None:
    split = make_split(questions, "sha")
    assert (len(split.dev), len(split.test)) == (50, 100)
    assert not set(split.dev) & set(split.test)
    types = {q.id: q.question_type for q in questions}
    assert sorted(Counter(types[i] for i in split.dev).values()) == [16, 17, 17]


def test_split_is_deterministic_and_seed_dependent(questions: list[Question]) -> None:
    assert make_split(questions, "sha") == make_split(list(reversed(questions)), "sha")
    assert make_split(questions, "sha", seed=1).dev != make_split(questions, "sha", seed=2).dev


def test_saved_split_is_frozen(tmp_path: Path, questions: list[Question]) -> None:
    path = tmp_path / "splits.json"
    split = make_split(questions, "sha")
    save_split(split, path)
    assert load_split(path) == split
    with pytest.raises(FileExistsError):
        save_split(make_split(questions, "sha", seed=7), path)
