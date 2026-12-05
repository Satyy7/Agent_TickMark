from __future__ import annotations

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from filings_rag.ingest.chunk import fixed_token_chunks
from filings_rag.ingest.metadata import DocMeta, parse_doc_name


@pytest.fixture
def word_tokenizer() -> Tokenizer:
    """One token per whitespace-separated word; enough to test windowing offline."""
    vocab = {"[UNK]": 0}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


META = DocMeta("3M_2018_10K", "3M", "10k", 2018, None)


def test_windows_respect_max_tokens_and_cover_all_text(word_tokenizer: Tokenizer) -> None:
    pages = [" ".join(f"p0w{i}" for i in range(7)), " ".join(f"p1w{i}" for i in range(7))]
    chunks = fixed_token_chunks(pages, META, word_tokenizer, max_tokens=5)
    assert [c.n_tokens for c in chunks] == [5, 5, 4]
    words = " ".join(c.text for c in chunks).split()
    assert words == " ".join(pages).split()


def test_page_ranges(word_tokenizer: Tokenizer) -> None:
    pages = ["a b c", "d e f", "g h i"]
    chunks = fixed_token_chunks(pages, META, word_tokenizer, max_tokens=4)
    assert [(c.page_start, c.page_end) for c in chunks] == [(0, 1), (1, 2), (2, 2)]


def test_chunk_ids_are_stable_and_carry_metadata(word_tokenizer: Tokenizer) -> None:
    chunks = fixed_token_chunks(["x y z"], META, word_tokenizer, max_tokens=2)
    assert [c.chunk_id for c in chunks] == [
        "3M_2018_10K::fixed2::00000",
        "3M_2018_10K::fixed2::00001",
    ]
    assert chunks[0].company == "3M" and chunks[0].period == 2018


def test_odd_line_breaks_become_newlines(word_tokenizer: Tokenizer) -> None:
    odd = "a\r\nb\rc\x0bd\x0ce\u2028f\u2029g"
    [chunk] = fixed_token_chunks([odd], META, word_tokenizer)
    assert chunk.text == "a\nb\nc\nd\ne\nf\ng"
    assert chunk.text.splitlines() == list("abcdefg")


def test_empty_pages_give_no_chunks(word_tokenizer: Tokenizer) -> None:
    assert fixed_token_chunks(["", "  "], META, word_tokenizer) == []


@pytest.mark.parametrize(
    ("name", "company", "doc_type", "period", "quarter"),
    [
        ("ADOBE_2022Q2_10Q", "ADOBE", "10q", 2022, 2),
        ("AMCOR_2022_8K_2022-04-26", "AMCOR", "8k", 2022, None),
        ("ULTABEAUTY_2023Q1_EARNINGS", "ULTABEAUTY", "earnings", 2023, 1),
        ("BOSTONPROPERTIES_2015_10K", "BOSTONPROPERTIES", "10k", 2015, None),
    ],
)
def test_parse_doc_name(
    name: str, company: str, doc_type: str, period: int, quarter: int | None
) -> None:
    meta = parse_doc_name(name)
    assert (meta.company, meta.doc_type, meta.period, meta.quarter) == (
        company,
        doc_type,
        period,
        quarter,
    )
