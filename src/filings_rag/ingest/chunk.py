"""Chunkers. `fixed_token_chunks` is the M1 baseline: the whole document as one token stream, cut
into windows of at most 510 tokens of the embedding model's tokenizer (512 with [CLS] and [SEP]),
no overlap, ignoring sections. Chunk text is sliced from the source, never detokenized."""

from __future__ import annotations

import bisect
import re
from dataclasses import asdict, dataclass
from typing import Any

from tokenizers import Tokenizer

from filings_rag.ingest.metadata import DocMeta

BASELINE_MAX_TOKENS = 510


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_name: str
    company: str
    doc_type: str
    period: int | None
    page_start: int  # 0-based PDF page index
    page_end: int
    n_tokens: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fixed_token_chunks(
    pages: list[str],
    meta: DocMeta,
    tokenizer: Tokenizer,
    max_tokens: int = BASELINE_MAX_TOKENS,
) -> list[Chunk]:
    page_starts, text = _join_pages(pages)
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    chunks = []
    for i, start_tok in enumerate(range(0, len(offsets), max_tokens)):
        window = offsets[start_tok : start_tok + max_tokens]
        start, end = window[0][0], window[-1][1]
        chunk_text = text[start:end].strip()
        if not chunk_text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{meta.doc_name}::fixed{max_tokens}::{i:05d}",
                doc_name=meta.doc_name,
                company=meta.company,
                doc_type=meta.doc_type,
                period=meta.period,
                page_start=_page_of(page_starts, start),
                page_end=_page_of(page_starts, max(start, end - 1)),
                n_tokens=len(window),
                text=chunk_text,
            )
        )
    return chunks


_ODD_LINE_BREAKS = re.compile("\r\n|[\r\x0b\x0c\x85\u2028\u2029]")


def normalize_text(text: str) -> str:
    """Map PDF line-break oddities (CR, VT, FF, NEL, LS, PS) to plain newlines."""
    return _ODD_LINE_BREAKS.sub("\n", text)


def _join_pages(pages: list[str]) -> tuple[list[int], str]:
    starts, parts, pos = [], [], 0
    for page in map(normalize_text, pages):
        starts.append(pos)
        parts.append(page)
        pos += len(page) + 1
    return starts, "\n".join(parts)


def _page_of(page_starts: list[int], char_pos: int) -> int:
    return bisect.bisect_right(page_starts, char_pos) - 1
