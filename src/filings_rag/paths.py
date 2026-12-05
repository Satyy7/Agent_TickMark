"""Project paths, resolved from this file so commands work from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"

DATA_DIR = ROOT / "data"
FINANCEBENCH_DIR = DATA_DIR / "raw" / "financebench"
QUESTIONS_PATH = FINANCEBENCH_DIR / "data" / "financebench_open_source.jsonl"
DOCUMENTS_PATH = FINANCEBENCH_DIR / "data" / "financebench_document_information.jsonl"
PDF_DIR = FINANCEBENCH_DIR / "pdfs"
MANIFEST_PATH = FINANCEBENCH_DIR / "manifest.json"
PARSED_DIR = DATA_DIR / "parsed"
CHUNKS_DIR = DATA_DIR / "chunks"
LLM_CACHE_PATH = DATA_DIR / "cache" / "llm.sqlite"
LEDGER_PATH = DATA_DIR / "ledger" / "costs.jsonl"

EVAL_DIR = ROOT / "eval"
SPLITS_PATH = EVAL_DIR / "datasets" / "splits.json"
RESULTS_DIR = EVAL_DIR / "results"
