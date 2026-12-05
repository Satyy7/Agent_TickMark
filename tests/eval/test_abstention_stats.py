from __future__ import annotations

import pytest

from filings_rag.eval.scorers.abstention import score_abstention
from filings_rag.eval.scorers.stats import (
    bootstrap_ci,
    by_group,
    paired_bootstrap,
    percentile,
)


def test_abstention_scores() -> None:
    should = [True, True, True, False, False, False, False]
    did = [True, True, False, True, False, False, False]
    s = score_abstention(should, did)
    assert s.precision == pytest.approx(2 / 3)
    assert s.recall == pytest.approx(2 / 3)
    assert s.wrong_refusal_rate == pytest.approx(1 / 4)
    assert (s.n_unanswerable, s.n_answerable) == (3, 4)


def test_abstention_undefined_ratios_are_none() -> None:
    s = score_abstention([False, False], [False, False])
    assert s.precision is None and s.recall is None and s.wrong_refusal_rate == 0.0


def test_bootstrap_ci_contains_mean_and_is_reproducible() -> None:
    values = [1.0] * 60 + [0.0] * 40
    ci = bootstrap_ci(values, n_resamples=2000)
    assert ci.estimate == pytest.approx(0.6)
    assert ci.low < 0.6 < ci.high
    assert ci.low > 0.45 and ci.high < 0.75
    assert bootstrap_ci(values, n_resamples=2000) == ci


def test_constant_sample_has_zero_width() -> None:
    ci = bootstrap_ci([0.5] * 20, n_resamples=500)
    assert ci.low == ci.high == 0.5


def test_paired_bootstrap_detects_consistent_improvement() -> None:
    baseline = [0.0] * 50 + [1.0] * 50
    candidate = [1.0] * 70 + [0.0] * 0 + [1.0] * 30
    diff = paired_bootstrap(baseline, candidate, n_resamples=2000)
    assert diff.estimate == pytest.approx(0.5)
    assert diff.excludes_zero()


def test_paired_bootstrap_no_difference_includes_zero() -> None:
    a = [1.0, 0.0] * 50
    b = [0.0, 1.0] * 25 + [1.0, 0.0] * 25
    diff = paired_bootstrap(a, b, n_resamples=2000)
    assert diff.estimate == pytest.approx(0.0)
    assert not diff.excludes_zero()


def test_percentile_interpolates() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 50) == 25.0
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile([7.0], 95) == 7.0


def test_by_group() -> None:
    assert by_group([1.0, 0.0, 1.0], ["a", "b", "a"]) == {"a": [1.0, 1.0], "b": [0.0]}
