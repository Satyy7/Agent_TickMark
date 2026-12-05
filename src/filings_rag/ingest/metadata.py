"""Document metadata (company, doc type, fiscal period) for every PDF: from FinanceBench's document
list, or parsed from the file name for the few PDFs the list omits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from filings_rag.eval.financebench import load_documents


@dataclass(frozen=True)
class DocMeta:
    doc_name: str
    company: str
    doc_type: str  # 10k, 10q, 8k, earnings, 10k_annualreport
    period: int | None
    quarter: int | None


_NAME = re.compile(
    r"^(?P<company>[A-Z0-9&]+)_(?P<year>\d{4})(?:Q(?P<q>[1-4]))?_(?P<type>[A-Za-z0-9]+)"
)


def parse_doc_name(doc_name: str) -> DocMeta:
    """e.g. ADOBE_2022Q2_10Q, AMCOR_2022_8K_2022-04-26, ULTABEAUTY_2023Q1_EARNINGS."""
    m = _NAME.match(doc_name)
    if m is None:
        return DocMeta(doc_name, doc_name.split("_")[0], "unknown", None, None)
    return DocMeta(
        doc_name=doc_name,
        company=m["company"],
        doc_type=m["type"].lower(),
        period=int(m["year"]),
        quarter=int(m["q"]) if m["q"] else None,
    )


def load_doc_metadata(documents_path: Path, pdf_dir: Path) -> dict[str, DocMeta]:
    listed = {d.doc_name: d for d in load_documents(documents_path)}
    metadata = {}
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        from_name = parse_doc_name(pdf.stem)
        doc = listed.get(pdf.stem)
        metadata[pdf.stem] = (
            DocMeta(pdf.stem, doc.company, doc.doc_type.lower(), doc.period, from_name.quarter)
            if doc
            else from_name
        )
    return metadata
