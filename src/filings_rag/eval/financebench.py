"""Typed loaders for the FinanceBench question and document-information files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Evidence:
    doc_name: str
    page: int  # as given by FinanceBench (`evidence_page_num`)
    text: str
    full_page_text: str


@dataclass(frozen=True)
class Question:
    id: str
    company: str
    doc_name: str
    question_type: str
    question_reasoning: str | None
    question: str
    answer: str
    justification: str
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class Document:
    doc_name: str
    company: str
    sector: str
    doc_type: str
    period: int
    link: str


def load_questions(path: Path) -> list[Question]:
    return [_question(row) for row in _read_jsonl(path)]


def load_documents(path: Path) -> list[Document]:
    return [
        Document(
            doc_name=row["doc_name"],
            company=row["company"],
            sector=row["gics_sector"],
            doc_type=row["doc_type"],
            period=int(row["doc_period"]),
            link=row["doc_link"],
        )
        for row in _read_jsonl(path)
    ]


def _question(row: dict[str, Any]) -> Question:
    return Question(
        id=row["financebench_id"],
        company=row["company"],
        doc_name=row["doc_name"],
        question_type=row["question_type"],
        question_reasoning=row.get("question_reasoning"),
        question=row["question"],
        answer=row["answer"],
        justification=row.get("justification") or "",
        evidence=tuple(
            Evidence(
                doc_name=ev["doc_name"],
                page=int(ev["evidence_page_num"]),
                text=ev["evidence_text"],
                full_page_text=ev.get("evidence_text_full_page") or "",
            )
            for ev in row["evidence"]
        ),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
