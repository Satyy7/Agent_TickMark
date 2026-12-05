"""Statistics for reporting: bootstrap confidence intervals, paired bootstrap comparisons of two
configurations on the same questions, percentiles and per-group breakdowns."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

N_RESAMPLES = 10_000
SEED = 20261205


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)


def bootstrap_ci(
    values: Sequence[float],
    *,
    level: float = 0.95,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> Interval:
    """Percentile bootstrap CI for the mean."""
    return _bootstrap_mean(values, level, n_resamples, seed)


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    level: float = 0.95,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> Interval:
    """CI for mean(candidate - baseline), resampling questions so both configs stay paired."""
    if len(baseline) != len(candidate):
        raise ValueError("paired samples must have the same length")
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    return _bootstrap_mean(diffs, level, n_resamples, seed)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty sequence")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def by_group[K: Hashable](values: Sequence[float], groups: Sequence[K]) -> dict[K, list[float]]:
    grouped: dict[K, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        grouped[group].append(value)
    return dict(grouped)


def _bootstrap_mean(values: Sequence[float], level: float, n_resamples: int, seed: int) -> Interval:
    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    rng = random.Random(seed)  # noqa: S311 - reproducible resampling, not security
    n = len(values)
    stats = sorted(mean(rng.choices(values, k=n)) for _ in range(n_resamples))
    alpha = (1 - level) / 2
    low = stats[math.floor(alpha * n_resamples)]
    high = stats[math.ceil((1 - alpha) * n_resamples) - 1]
    return Interval(mean(values), low, high)
