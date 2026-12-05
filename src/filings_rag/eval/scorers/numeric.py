"""Numeric correctness. A gold answer that is a bare number ("$1577.00", "16.5%", "-3.7") is
checked by code: the system answer is correct if any number in it is within ±1% of the gold value.
Other gold answers return None and are graded by the judge."""

from __future__ import annotations

import re
from dataclasses import dataclass

TOLERANCE = 0.01

_GOLD = re.compile(r"^\s*(?P<sign>[-\u2212])?\s*\$?\s*(?P<num>[\d,]*\.?\d+)\s*(?P<pct>%)?\s*$")
_NUMBER = re.compile(
    r"(?P<open>\()?(?P<sign>[-\u2212])?\s?(?P<cur>\$)?\s?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?P<close>\))?\s?(?P<pct>%|percent\b)?"
    r"(?:\s?(?P<scale>thousand|million|billion|trillion)\b)?",
    re.IGNORECASE,
)
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}


@dataclass(frozen=True)
class Number:
    value: float  # signed, as written, before any scale word
    scale: float
    is_percent: bool
    text: str


@dataclass(frozen=True)
class NumericResult:
    gold: float
    correct: bool
    matched_text: str | None
    sign_mismatch: bool  # matched only in absolute value, e.g. "decreased by 5%" vs gold "-5%"


def parse_gold(answer: str) -> Number | None:
    m = _GOLD.match(answer)
    if m is None:
        return None
    value = float(m["num"].replace(",", ""))
    return Number(-value if m["sign"] else value, 1.0, bool(m["pct"]), answer.strip())


def extract_numbers(text: str) -> list[Number]:
    numbers = []
    for m in _NUMBER.finditer(text):
        value = float(m["num"].replace(",", ""))
        negative = bool(m["sign"]) or bool(m["open"] and m["close"])
        scale = _SCALES.get((m["scale"] or "").lower(), 1.0)
        numbers.append(Number(-value if negative else value, scale, bool(m["pct"]), m[0].strip()))
    return numbers


def score_numeric(gold_answer: str, system_answer: str) -> NumericResult | None:
    gold = parse_gold(gold_answer)
    if gold is None:
        return None
    candidates = [n for n in extract_numbers(system_answer) if not _looks_like_year(n, gold)]
    sign_only: Number | None = None
    for candidate in candidates:
        for value in _variants(candidate, gold):
            if _close(value, gold.value):
                return NumericResult(gold.value, True, candidate.text, False)
            if sign_only is None and _close(abs(value), abs(gold.value)):
                sign_only = candidate
    if sign_only is not None:
        return NumericResult(gold.value, True, sign_only.text, True)
    return NumericResult(gold.value, False, None, False)


def _variants(n: Number, gold: Number) -> list[float]:
    """Readings of one number that mean the same quantity: with or without its scale word,
    re-expressed in thousands/millions/billions, and percent <-> fraction."""
    scaled = n.value * n.scale
    values = [n.value, scaled, scaled / 1e3, scaled / 1e6, scaled / 1e9]
    if gold.is_percent and not n.is_percent:
        values.append(n.value * 100)
    if n.is_percent and not gold.is_percent:
        values.append(n.value / 100)
    return values


def _close(value: float, gold: float) -> bool:
    if gold == 0:
        return value == 0
    return abs(value - gold) <= TOLERANCE * abs(gold)


def _looks_like_year(n: Number, gold: Number) -> bool:
    is_year = n.value.is_integer() and 1900 <= n.value <= 2100 and n.text.isdigit()
    gold_is_year = gold.value.is_integer() and 1900 <= gold.value <= 2100
    return is_year and not gold_is_year
