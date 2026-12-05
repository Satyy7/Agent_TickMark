# Decisions log

Each entry: date, decision, alternatives considered, reason, evidence (metric) when there is one.

---

### 2026-12-05 — Python package uses the `src/filings_rag/` layout
- **Decision:** code lives in `src/filings_rag/<module>/`; module names follow CLAUDE.md Section 8.
- **Alternatives:** a top-level package literally named `src` (imports like `src.llm.client`).
- **Reason:** `src` as a package name is non-standard, collides easily, and breaks packaging tools; the src-layout with a named package is what uv/hatch expect and keeps tests importing the installed package.
- **Evidence:** n/a.

### 2026-12-05 — Python 3.12 pinned via `.python-version`
- **Decision:** `requires-python = ">=3.12,<3.13"`; uv manages the interpreter.
- **Alternatives:** the system Python 3.13.
- **Reason:** brief fixes 3.12; ONNX/fastembed/Docling wheels are most reliable there.
- **Evidence:** n/a.

### 2026-12-05 — M1 baseline chunks are 510 tokens, not 512 (proposed; confirm in M1)
- **Decision:** the "fixed 512-token" baseline uses 510 content tokens.
- **Alternatives:** 512 content tokens.
- **Reason:** bge-base-en-v1.5's 512-token limit includes `[CLS]` and `[SEP]`; 512 content tokens would be silently truncated by 2.
- **Evidence:** n/a.

### 2026-12-05 — Groq accessed via the official `groq` SDK, with its retries disabled
- **Decision:** use the `groq` Python SDK with `max_retries=0`; our client owns retry logic (exact `retry-after` wait, max 3 retries) and reads headers via `with_raw_response`.
- **Alternatives:** plain `httpx` against the OpenAI-compatible endpoint.
- **Reason:** the SDK gives typed responses, tool-call schemas and Batch API helpers maintained by Groq; disabling its built-in retries removes the conflict with the brief's retry rule. User preference.
- **Evidence:** n/a.

### 2026-12-05 — Local model cache at `D:\ragnition\models`
- **Decision:** `MODEL_CACHE_DIR=D:\ragnition\models` in `.env`.
- **Evidence:** verified present: `models--Qdrant--bge-base-en-v1.5-onnx-Q` (snapshot 199291f, `model_optimized.onnx` 218 MB, tokenizer) and `models--BAAI--bge-reranker-base` (snapshot 2cfc18c, `onnx/model.onnx` 1.11 GB, tokenizer).

### 2026-12-05 — Human labels (judge calibration) drawn from dev answers (assumed; user to confirm)
- **Decision:** the 50 hand-labelled answers come from dev-set questions.
- **Alternatives:** test-set questions.
- **Reason:** keeps the test set unseen until M7.
- **Evidence:** n/a.
