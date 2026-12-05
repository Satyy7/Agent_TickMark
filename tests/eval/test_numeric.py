from __future__ import annotations

import pytest

from filings_rag.eval.scorers.numeric import extract_numbers, parse_gold, score_numeric


@pytest.mark.parametrize(
    ("gold", "value", "pct"),
    [
        ("$1577.00", 1577.0, False),
        ("16.5%", 16.5, True),
        ("-3.7", -3.7, False),
        ("0.66", 0.66, False),
    ],
)
def test_parse_gold_numbers(gold: str, value: float, pct: bool) -> None:
    parsed = parse_gold(gold)
    assert parsed is not None
    assert (parsed.value, parsed.is_percent) == (value, pct)


@pytest.mark.parametrize("gold", ["Yes. It decreased.", "$411 million in FY2022", ""])
def test_text_gold_answers_go_to_the_judge(gold: str) -> None:
    assert score_numeric(gold, "anything 411") is None


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        ("$1577.00", "3M's FY2018 capital expenditure was $1,577 million."),
        ("$1577.00", "Capex was about $1.58 billion."),  # within 1% after rescaling
        ("16.5%", "The margin was 16.5%."),
        ("16.5%", "The margin was 0.165."),
        ("0.66", "The quick ratio is 0.66."),
        ("-3.7", "Change: (3.7)"),
        ("$32780.00", "Revenue of $32.78 billion"),
    ],
)
def test_correct_numeric_answers(gold: str, answer: str) -> None:
    result = score_numeric(gold, answer)
    assert result is not None and result.correct and not result.sign_mismatch


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        ("$1577.00", "Capex was $1,600 million."),  # off by 1.5%
        ("0.66", "The ratio is 0.70."),
        ("16.5%", "The filings do not say."),
        ("$1577.00", "In FY2018 the figure was not disclosed."),  # year is not a candidate
    ],
)
def test_wrong_numeric_answers(gold: str, answer: str) -> None:
    result = score_numeric(gold, answer)
    assert result is not None and not result.correct


def test_unicode_minus_sign() -> None:
    result = score_numeric("\u22123.7", "The change was -3.7.")
    assert result is not None and result.correct and not result.sign_mismatch


def test_sign_mismatch_is_flagged() -> None:
    result = score_numeric("-3.7", "Margin decreased by 3.7 points.")
    assert result is not None and result.correct and result.sign_mismatch


def test_extract_handles_commas_parentheses_and_scale() -> None:
    values = [(n.value, n.scale) for n in extract_numbers("(1,234) and $2.5 billion and 7%")]
    assert values == [(-1234.0, 1.0), (2.5, 1e9), (7.0, 1.0)]
