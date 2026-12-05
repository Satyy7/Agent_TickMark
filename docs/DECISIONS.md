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

### 2026-12-05 — M1 baseline ingest
- **Page numbering:** FinanceBench `evidence_page_num` is 0-based, the same as PyMuPDF's page index. Evidence: all 189 evidence passages fuzzy-match (≥80) the PDF page at offset 0; none match better at ±1.
- **PyMuPDF text:** 368 PDFs, 54,120 pages, parsed in 40 s on 6 processes. 341 pages are near-empty, and no document is mostly empty, so no OCR is needed.
- **Line-break normalisation:** CR, VT, FF, NEL and the Unicode line and paragraph separators (U+2028/U+2029) are mapped to `\n` before chunking. Found: 80 VT, 66 FF, 88 CR and 1 LS, in 2 documents. Reason: `str.splitlines()` and editors treat them as line breaks, which split JSONL records.
- **Baseline chunks:** fixed 510 tokens of the bge tokenizer, with no overlap and no section awareness. Each document is one token stream, and chunk text is sliced from the source by token offsets. Result: 72,976 chunks, 37.1M tokens, mean 509.
- **Query instruction:** queries are embedded with bge's recommended prefix "Represent this sentence for searching relevant passages: "; passages without it. fastembed does not add it.
- **Generated data is not committed:** `data/parsed/`, `data/chunks/` and `data/embeddings/` are regenerable (parse 40 s, chunk ~6 min) and too large for git. This replaces the earlier plan to commit parsed text; Docling output will be reconsidered in M2.
- **Atomic writes:** chunk files, parse-cache files and embedding parts are written to a temporary file and renamed when complete. Embeddings record the SHA-256 of their chunk file and are discarded if it changes. Evidence for the need: a run interrupted when the VS Code window closed left a truncated 6,464-line chunk file.
- **Qdrant:** `qdrant/qdrant:v1.20.3`, matching `qdrant-client` 1.20. Collection `<strategy>_dense` has a named vector `dense` (768-d, cosine), the full chunk as payload, keyword/integer payload indexes on doc_name, company, doc_type and period, and `embedding_model` in the collection metadata. Point IDs are UUID5 of the chunk ID.

### 2026-12-05 — Scorer definitions (M0)
- **Numeric correctness:** applies when the gold answer is a bare number (52 of 150 questions: all 50 metrics-generated, plus 1 domain-relevant and 1 novel-generated). Correct if any number in the system answer is within ±1% of gold. Accepted readings: with or without a scale word, re-expressed in thousands/millions/billions, percent ↔ fraction. Bare years (1900–2100) are not candidates. A match in absolute value only is counted correct but flagged `sign_mismatch`, so it can be audited in the failure analysis. **Known leniency:** an answer listing many numbers can match by chance. Alternative (score only the first number) rejected: the first number is often a year or a different line item. Revisit once real answers exist.
- **Retrieval relevance:** a chunk is relevant to an evidence passage if it comes from the same document and `rapidfuzz.partial_ratio` (shorter text inside longer, whitespace/case-normalised) ≥ 80, the shorter text being ≥ 100 characters. Threshold 80 is **provisional**, to be tuned on dev by hand-checking matches near the boundary. Evidence passages: median 1,271 chars, max 6,362, so a chunk may hold only part of one.
- **Recall@k** = share of a question's evidence passages matched in the top k. **MRR** = 1/rank of the first relevant chunk. **nDCG@10** = binary gains, each evidence passage credited once.
- **nDCG fix (found by the oracle run):** a chunk's gain is the number of evidence passages it newly covers, and nDCG is capped at 1. With binary gains, the oracle scored 0.989 on dev: question `financebench_id_01912` has three near-identical ~140-character passages, and the first chunk matched all three. Evidence: oracle nDCG@10 went from 0.989 to 1.000.
- **Statistics:** percentile bootstrap, 10,000 resamples, fixed seed. Paired bootstrap over per-question differences for comparisons. Abstention precision/recall treat "abstained" as the positive class.

### 2026-12-05 — FinanceBench pinned and split frozen
- **Decision:** data is downloaded from `patronus-ai/financebench` at commit `cc39aeb4af…` (full SHA in `data/raw/financebench/manifest.json`, with per-file SHA-256). Dev/test split: 50/100, stratified by `question_type` (largest-remainder allocation: dev = 17 domain-relevant, 17 metrics-generated, 16 novel-generated), seed `20261205`, saved to `eval/datasets/splits.json` with the questions file's SHA-256. The split command refuses to overwrite it.
- **Alternatives:** unstratified random split; stratifying by company too.
- **Reason:** results are reported per question type, so each type needs a stable share of dev. Stratifying by company as well would leave cells of size 1–2.
- **Evidence:** n/a.

### 2026-12-05 — Evaluation code lives in the package; evaluation data at top-level `eval/`
- **Decision:** scorers, splits and loaders are in `src/filings_rag/eval/`; datasets and run results are in `eval/datasets/` and `eval/results/`.
- **Reason:** keeps all importable code in one package while matching the brief's data layout.

### 2026-12-05 — Free tiers and preview models allowed; three-way judge calibration (user decision; refines the entry below)
- **Decision:** all LLM use defaults to free tiers (Groq Free, Gemini free tier). Preview models are allowed. M5 calibrates three judges against the 50 human labels: `openai/gpt-oss-120b` (Groq; same family as the generator), `gemini-3.1-flash-lite` (small, other family) and a larger Gemini model (other family). The winner is chosen by Cohen's kappa, with flip rate, parse failures and leniency as tie-breakers.
- **Alternatives:** paid Flash-Lite only (~$1.9 projected); paid larger Gemini (projected ~$10 at 2027 prices, over budget).
- **Reason:** the user prioritises meaningful results over strict production-only/privacy constraints. Free tiers make a stronger judge affordable ($0), and comparing three judges across size and family is itself a measured result (including whether a same-family judge favours the generator).
- **Risks:** free-tier rate limits make judge runs slower (handled by the limiter and cache); preview models can change, so the returned model version is logged; free-tier data may be used by providers (accepted by the user).
- **Budget role:** the $9.00 stop stays enforced; paid tiers are an escape hatch needing approval per run.
- **Evidence:** TBD (M5 calibration).

### 2026-12-05 — Judge candidate switched from DeepSeek to Gemini 3.1 Flash-Lite (user decision; superseded in part by the entry above)
- **Decision:** judge candidates for M5 calibration are `gemini-3.1-flash-lite` (Google, paid tier) and `openai/gpt-oss-120b` (Groq, free). A larger Gemini model is kept only as a reserve if both fail calibration.
- **Alternatives:** DeepSeek (dropped by the user); a larger Gemini model at $0.75/$3.75 per 1M tokens in/out (2026 price), doubling to $1.50/$7.50 from 2027-01-01.
- **Reason:** Flash-Lite ($0.25 in / $1.50 out per 1M, user-supplied from Google's pricing page) is a different family from the generator, and its projected judge cost (~$1.9, rough pre-measurement estimate) leaves budget headroom. The larger model's projected cost at 2027 prices (~$10) exceeds the whole budget, and judge runs will happen after 2027-01-01.
- **To verify in M5:** Flash-Lite is a production (not preview) model; thinking-token usage; whether calibration shows leniency.
- **Evidence:** TBD (M5 calibration).

### 2026-12-05 — [SUPERSEDED] Generator on Groq, judge candidate on DeepSeek (user decision)
- **Decision:** Groq `openai/gpt-oss-20b` remains the generator (Free tier). DeepSeek's paid API is the primary judge candidate; `openai/gpt-oss-120b` (Groq, free) is kept as the comparison in judge calibration. Final judge is still chosen in M5 by Cohen's kappa against the 50 human labels, plus flip rate and parse failures.
- **Alternatives:** (a) DeepSeek as generator too; (b) Groq-only with `qwen/qwen3.8-27b` or `allam-2-7b` as the different-family judge.
- **Reason:** a judge from a different family than the generator avoids same-family bias; on Groq the different-family options are uncertain (`qwen3.8-27b` may be preview-only) or small (`allam-2-7b`). Keeping generation on Groq costs $0. Judge volume is small (~hundreds of short calls).
- **Risks/limitations:** DeepSeek model names are moving aliases, so the exact version can't be pinned. Mitigation: log the model version returned with each response; run all judge calls of one comparison in one window; state this in the README. Requests are processed on DeepSeek's servers in China (public filings data only).
- **Cost:** both providers share the single $9.00 hard stop and ledger. DeepSeek prices to be filled in by the user from DeepSeek's pricing page.
- **Evidence:** TBD (M5 calibration).

### 2026-12-05 — LLM client design (M0)
- **Budget guard uses worst-case reservations.** Before a live call we reserve its worst-case cost (estimated input + full `max_tokens` output). A call is refused if ledger spend + in-flight reservations + this worst case > $9.00. The real cost (from API token counts) is written to the ledger afterwards. Alternative: check spend only after calls; rejected because concurrent calls could jointly overshoot.
- **No price, no live call.** A model with a null price in `config/pricing.yaml` cannot be called live; dry runs report its cost as TBD.
- **Dry-run token counts are a conservative character-based estimate** (3 chars/token + per-message overhead). Alternative: the exact o200k tokenizer via `tiktoken`, rejected for now because it downloads tokenizer files at runtime. The ledger records real counts, so the ratio can be checked once real calls exist.
- **Client-side pacing.** A rate limiter enforces RPM/TPM (waits) and RPD/TPD (raises `DailyLimitReached`, so a run stops and resumes from the cache) per model from `config/limits.yaml`, and is seeded from the last 24 h of the ledger. 429s are still handled: wait exactly `retry-after` (60 s only if the header is missing), max 3 retries.
- **Failures are logged, never substituted.** Failed calls go into the ledger with `error` set and cost 0, are not cached, and are not retried by another model.
- **Costs are recorded at list price even on the Free tier** (pending user OK on README wording "cost at list price").

### 2026-12-05 — Local model cache at `D:\ragnition\models`
- **Decision:** `MODEL_CACHE_DIR=D:\ragnition\models` in `.env`.
- **Evidence:** verified present: `models--Qdrant--bge-base-en-v1.5-onnx-Q` (snapshot 199291f, `model_optimized.onnx` 218 MB, tokenizer) and `models--BAAI--bge-reranker-base` (snapshot 2cfc18c, `onnx/model.onnx` 1.11 GB, tokenizer).

### 2026-12-05 — Human labels (judge calibration) drawn from dev answers (assumed; user to confirm)
- **Decision:** the 50 hand-labelled answers come from dev-set questions.
- **Alternatives:** test-set questions.
- **Reason:** keeps the test set unseen until M7.
- **Evidence:** n/a.
