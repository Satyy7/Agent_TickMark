"""Model prices from config/pricing.yaml and cost computation from token counts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from filings_rag.llm.errors import ConfigError
from filings_rag.llm.types import Usage

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None


def load_pricing(path: Path) -> dict[str, ModelPrice]:
    """Models whose input or output price is null are left out (their price is TBD)."""
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = data.get("models") or {}
    prices: dict[str, ModelPrice] = {}
    for model_id, entry in models.items():
        entry = entry or {}
        inp, out = entry.get("input_per_mtok"), entry.get("output_per_mtok")
        if inp is None or out is None:
            continue
        cached = entry.get("cached_input_per_mtok")
        for name, value in (("input", inp), ("output", out), ("cached_input", cached)):
            if value is not None and (not isinstance(value, int | float) or value < 0):
                raise ConfigError(f"{model_id}: {name} price must be a non-negative number")
        prices[model_id] = ModelPrice(
            float(inp), float(out), None if cached is None else float(cached)
        )
    return prices


def cost_usd(price: ModelPrice, usage: Usage) -> float:
    cached = min(usage.cached_input_tokens, usage.input_tokens)
    uncached = usage.input_tokens - cached
    cached_rate = (
        price.cached_input_per_mtok
        if price.cached_input_per_mtok is not None
        else price.input_per_mtok
    )
    return (
        uncached * price.input_per_mtok
        + cached * cached_rate
        + usage.output_tokens * price.output_per_mtok
    ) / PER_MILLION
