# Progress

## Working agreement
See CLAUDE.md Section 1 amendment: Claude handles code/files/venv/tests directly; architecture and anything costing money need approval; the user runs evaluations.

## M0 — scaffold and harness
- [x] Step 1: repo skeleton, uv project (Python 3.12, ruff, mypy strict, pytest), `.env.example`, `.gitignore`, docs stubs
- [ ] Docker Qdrant (`docker-compose.yml`)
- [x] Config files: `config/models.yaml`, `config/limits.yaml`, `config/pricing.yaml` (prices TBD — user fills in)
- [x] LLM client (`src/filings_rag/llm/`): SQLite cache, budget guard ($9.00 stop), cost ledger, dry-run estimates, rate limiter, 429 handling, Groq SDK backend, fake backend; 45 offline tests
- [x] Typer CLI (`uv run fr download | split | budget`)
- [x] FinanceBench metadata downloaded (commit `cc39aeb4af`) and dev/test split frozen in `eval/datasets/splits.json`
- [x] FinanceBench PDFs: 368 files verified against the manifest. 7 PDFs lack document-info metadata (derive from file names in M2).
- [x] Scorers (`src/filings_rag/eval/scorers/`): numeric ±1%, retrieval (recall@5/10, MRR, nDCG@10), abstention, bootstrap/paired bootstrap, percentiles. 90 offline tests.
- [ ] Judge-based scorers (correctness for text answers, RAG triad, citation precision): M5
- [x] `docs/PREREGISTRATION.md`
- [x] Done-check: `fr eval --system dummy-oracle` scores 1.000 on every code-scored metric and `dummy-abstain` scores 0.000, at $0. Result files in `eval/results/`. The test split is locked behind `--allow-test`.
- [ ] Docker Qdrant: moved to M1, when the first index is built

**M0 complete (2026-12-05).**

## M1 — naive baseline (next)
- [x] PyMuPDF parsing (`fr parse`): 368 docs, 54,120 pages, 40 s
- [x] Fixed 510-token chunks (`fr chunk`): 72,976 chunks
- [ ] Embeddings (`fr embed`, resumable, run detached: see "Long jobs" below)
- [ ] Qdrant index (`docker compose up -d qdrant`, then `fr index`)
- [ ] Ladder row 1: `fr eval --system retrieval-dense-fixed510` ($0)
- [ ] Generator prompt, dry-run, then baseline answer run on dev (needs approval)
- [x] `evidence_page_num` is 0-based (verified)

### Long jobs
Run them detached from VS Code, so closing the window doesn't kill them; logs go to `logs/`. Don't open `data/chunks/*.jsonl` in VS Code: at 187 MB it can freeze the window.
- [ ] Tune and freeze the relevance-match threshold on dev
- [ ] Ladder row 1 (retrieval, $0), then baseline answer metrics on dev (Groq free tier, with approval)

## Environment notes
- This machine sits behind a TLS-inspecting proxy: `uv sync` fails with `invalid peer certificate: UnknownIssuer` unless run as `uv sync --system-certs`. Python HTTP clients (EDGAR, FinanceBench, Groq) will need the system trust store too (e.g. `truststore`).

- Groq account is on the **Free tier** (Developer upgrades paused by Groq as of 2026-12-05). Limits from the user's console, 2026-12-05, per model:
  - `openai/gpt-oss-20b` and `openai/gpt-oss-120b`: 30 RPM, 1K RPD, **8K TPM**, **200K TPD**.
  - Other chat models listed: `qwen/qwen3.8-27b` (same limits), `allam-2-7b` (30 RPM, 7K RPD, 6K TPM, 500K TPD). No Llama chat model is listed.
  - Consequences: the client must pace by tokens per minute before calls (not only react to 429s); a single request must stay well under 8K tokens; large runs span days. Costs are still recorded at list price.

## Planned for M5
- Gemini backend under the same client, cache, ledger and $9.00 stop, for judge candidate `gemini-3.1-flash-lite`; add its prices and limits to config; confirm it is a production model.

## Open items
- Is FinanceBench's `evidence_page_num` 0-based or 1-based? Check against the PDFs once downloaded.
- Corpus scope: all 368 PDFs vs. the 84 referenced by questions (Docling CPU time).
- Judge candidate from a different family: check on Groq's models page whether `qwen/qwen3.8-27b` is a production model (decide in M5).
- `SEC_USER_AGENT` value — user fills in `.env`.
- Groq prices for `config/pricing.yaml` — user fills in.
