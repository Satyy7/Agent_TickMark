"""Abstention metrics: does the system refuse exactly when the filings cannot answer?
An abstention is the positive class."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AbstentionScores:
    precision: float | None  # of the refusals, the share that were on unanswerable questions
    recall: float | None  # of the unanswerable questions, the share refused
    wrong_refusal_rate: float | None  # of the answerable questions, the share refused
    n_unanswerable: int
    n_answerable: int


def score_abstention(should_abstain: Sequence[bool], abstained: Sequence[bool]) -> AbstentionScores:
    if len(should_abstain) != len(abstained):
        raise ValueError("should_abstain and abstained must have the same length")
    pairs = list(zip(should_abstain, abstained, strict=True))
    tp = sum(s and a for s, a in pairs)
    fp = sum(a and not s for s, a in pairs)
    n_unanswerable = sum(should_abstain)
    n_answerable = len(pairs) - n_unanswerable
    return AbstentionScores(
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, n_unanswerable),
        wrong_refusal_rate=_ratio(fp, n_answerable),
        n_unanswerable=n_unanswerable,
        n_answerable=n_answerable,
    )


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None
