# Progress

## Working agreement
See CLAUDE.md Section 1 amendment: Claude handles code/files/venv/tests directly; architecture and anything costing money need approval; the user runs evaluations.

## M0 — scaffold and harness
- [x] Step 1: repo skeleton, uv project (Python 3.12, ruff, mypy strict, pytest), `.env.example`, `.gitignore`, docs stubs
- [ ] Docker Qdrant (`docker-compose.yml`)
- [ ] Config files: `config/models.yaml`, `config/pricing.yaml` (user fills prices)
- [ ] LLM client: SQLite cache, budget guard ($9.00 stop), cost ledger, dry-run, 429 handling; fake LLM
- [ ] Typer CLI skeleton (`uv run fr ...`)
- [ ] FinanceBench download + frozen dev/test split (seeded)
- [ ] Scorers + unit tests on hand-made examples
- [ ] `docs/PREREGISTRATION.md`
- [ ] Done-check: dummy answerer scored end to end at $0

## Environment notes
- This machine sits behind a TLS-inspecting proxy: `uv sync` fails with `invalid peer certificate: UnknownIssuer` unless run as `uv sync --system-certs`. Python HTTP clients (EDGAR, FinanceBench, Groq) will need the system trust store too (e.g. `truststore`).

- Groq account is on the **Free tier** (Developer upgrades paused by Groq as of 2026-12-05). Limits from the user's console, 2026-12-05, per model:
  - `openai/gpt-oss-20b` and `openai/gpt-oss-120b`: 30 RPM, 1K RPD, **8K TPM**, **200K TPD**.
  - Other chat models listed: `qwen/qwen3.8-27b` (same limits), `allam-2-7b` (30 RPM, 7K RPD, 6K TPM, 500K TPD). No Llama chat model is listed.
  - Consequences: the client must pace by tokens per minute before calls (not only react to 429s); a single request must stay well under 8K tokens; large runs span days. Costs are still recorded at list price.

## Open items
- Judge candidate from a different family: check on Groq's models page whether `qwen/qwen3.8-27b` is a production model (decide in M5).
- `SEC_USER_AGENT` value — user fills in `.env`.
- Groq prices for `config/pricing.yaml` — user fills in.
