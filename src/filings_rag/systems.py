"""Registry of every system `fr eval` can run. Built lazily, so dummy runs need no models or
Qdrant."""

from __future__ import annotations

from collections.abc import Callable

from filings_rag.eval.dummy import AbstainSystem, OracleSystem
from filings_rag.eval.system import System


def _dense_fixed510() -> System:
    from filings_rag.retrieval.dense import DenseRetrievalSystem

    return DenseRetrievalSystem("fixed510")


SYSTEMS: dict[str, Callable[[], System]] = {
    "dummy-oracle": OracleSystem,
    "dummy-abstain": AbstainSystem,
    "retrieval-dense-fixed510": _dense_fixed510,
}
