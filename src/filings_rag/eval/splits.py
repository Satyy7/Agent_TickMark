"""Frozen dev/test split of FinanceBench: stratified by question type, fixed seed, written once to
eval/datasets/splits.json and never regenerated silently."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from filings_rag.eval.financebench import Question

SEED = 20261205
DEV_SIZE = 50


@dataclass(frozen=True)
class Split:
    seed: int
    dev: tuple[str, ...]
    test: tuple[str, ...]
    questions_sha256: str


def make_split(
    questions: list[Question], questions_sha256: str, seed: int = SEED, dev_size: int = DEV_SIZE
) -> Split:
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in sorted(questions, key=lambda q: q.id):
        by_type[q.question_type].append(q.id)

    rng = random.Random(seed)  # noqa: S311 - reproducible shuffle, not security
    for ids in by_type.values():
        rng.shuffle(ids)

    quotas = _largest_remainder(
        {t: len(ids) for t, ids in by_type.items()}, dev_size, len(questions)
    )
    dev = [i for t, ids in sorted(by_type.items()) for i in ids[: quotas[t]]]
    test = [i for t, ids in sorted(by_type.items()) for i in ids[quotas[t] :]]
    return Split(seed, tuple(sorted(dev)), tuple(sorted(test)), questions_sha256)


def save_split(split: Split, path: Path, *, force: bool = False) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; the split is frozen (use force to replace)")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": split.seed,
        "questions_sha256": split.questions_sha256,
        "dev_size": len(split.dev),
        "test_size": len(split.test),
        "dev": list(split.dev),
        "test": list(split.test),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_split(path: Path) -> Split:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Split(data["seed"], tuple(data["dev"]), tuple(data["test"]), data["questions_sha256"])


def _largest_remainder(group_sizes: dict[str, int], take: int, total: int) -> dict[str, int]:
    """Allocate `take` items across groups in proportion to their sizes, summing exactly to
    `take`; ties go to groups in name order."""
    exact = {g: take * n / total for g, n in group_sizes.items()}
    quotas = {g: int(x) for g, x in exact.items()}
    leftover = take - sum(quotas.values())
    for g in sorted(exact, key=lambda g: (-(exact[g] - quotas[g]), g))[:leftover]:
        quotas[g] += 1
    return quotas
