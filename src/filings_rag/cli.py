"""The `fr` command-line tool: one entry point for every project task."""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict

import typer
from dotenv import load_dotenv

from filings_rag import paths
from filings_rag.eval.financebench import load_questions
from filings_rag.eval.runner import SplitLockedError, run_system, save_result, select_questions
from filings_rag.eval.splits import load_split, make_split, save_split
from filings_rag.http import make_http_client
from filings_rag.ingest.download import download_financebench
from filings_rag.ingest.parse_pymupdf import parse_corpus
from filings_rag.ingest.pipeline import STRATEGIES, build_chunks, pdf_inventory, read_chunks
from filings_rag.llm.client import HARD_STOP_USD
from filings_rag.llm.ledger import Ledger
from filings_rag.retrieval.embed import build_embeddings
from filings_rag.systems import SYSTEMS

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def _setup() -> None:
    load_dotenv(paths.ROOT / ".env")


@app.command()
def download(
    pdfs: bool = typer.Option(True, help="Also download the PDFs (~700 MB)."),
    ref: str | None = typer.Option(None, help="Git ref to pin; default reuses the manifest's."),
) -> None:
    """Download the FinanceBench open-source sample into data/raw/financebench/."""
    done = Counter[str]()

    def report(path: str, skipped: bool) -> None:
        done["skipped" if skipped else "downloaded"] += 1
        if not skipped:
            typer.echo(f"  {path}")

    with make_http_client() as client:
        manifest = download_financebench(
            paths.FINANCEBENCH_DIR, client, ref=ref, include_pdfs=pdfs, on_file=report
        )
    typer.echo(
        f"FinanceBench @ {manifest['commit'][:10]}: {len(manifest['files'])} files "
        f"({done['downloaded']} downloaded, {done['skipped']} already present)"
    )


@app.command()
def parse(workers: int = typer.Option(6, help="Parallel worker processes.")) -> None:
    """Parse every PDF to per-page text with PyMuPDF (cached; unchanged PDFs are skipped)."""
    done = Counter[str]()

    def report(name: str, cached: bool) -> None:
        done["cached" if cached else "parsed"] += 1

    start = time.perf_counter()
    parse_corpus(pdf_inventory(), paths.PARSED_DIR, workers=workers, on_done=report)
    typer.echo(
        f"{done['parsed']} parsed, {done['cached']} cached in {time.perf_counter() - start:.1f}s"
    )


@app.command()
def chunk(
    strategy: str = typer.Option("fixed510", help=f"One of: {', '.join(STRATEGIES)}."),
) -> None:
    """Chunk the parsed corpus and write data/chunks/<strategy>.jsonl."""
    start = time.perf_counter()
    path = build_chunks(strategy)
    sizes = [c.n_tokens for c in read_chunks(strategy)]
    typer.echo(
        f"{len(sizes)} chunks, {sum(sizes):,} tokens, mean {sum(sizes) / len(sizes):.0f} "
        f"-> {path.relative_to(paths.ROOT)} in {time.perf_counter() - start:.1f}s"
    )


@app.command()
def embed(
    strategy: str = typer.Option("fixed510", help="Chunk file to embed."),
    limit: int | None = typer.Option(None, help="Embed only the first N chunks (timing)."),
) -> None:
    """Embed chunks with the local bge-base model (resumable; finished parts are kept)."""
    start = time.perf_counter()

    def report(part: int, total: int) -> None:
        rate = total / (time.perf_counter() - start)
        typer.echo(f"  part {part}: {total} chunks, {rate:.1f} chunks/s")

    out = build_embeddings(strategy, limit=limit, on_part=report)
    typer.echo(f"-> {out.relative_to(paths.ROOT)} in {time.perf_counter() - start:.1f}s")


@app.command()
def index(strategy: str = typer.Option("fixed510", help="Chunk file to index.")) -> None:
    """Load chunks and their saved embeddings into a fresh Qdrant collection (needs Docker)."""
    from filings_rag.retrieval.dense import collection_name
    from filings_rag.retrieval.embed import load_embeddings
    from filings_rag.retrieval.qdrant_store import connect, create_collection, upsert_chunks

    n_chunks = sum(1 for _ in read_chunks(strategy))
    vectors = load_embeddings(strategy, expected_rows=n_chunks)
    client = connect()
    name = collection_name(strategy)
    create_collection(client, name, {"chunking": strategy, "n_chunks": n_chunks})
    start = time.perf_counter()

    def report(done: int) -> None:
        if done % 10_000 < 256 or done == n_chunks:
            typer.echo(f"  {done}/{n_chunks} points")

    upsert_chunks(client, name, read_chunks(strategy), vectors, on_batch=report)
    count = client.count(name, exact=True).count
    typer.echo(f"{name}: {count} points in {time.perf_counter() - start:.1f}s")


@app.command()
def split(force: bool = typer.Option(False, help="Replace the frozen split (avoid).")) -> None:
    """Create the frozen, stratified dev/test split of FinanceBench."""
    questions = load_questions(paths.QUESTIONS_PATH)
    sha = hashlib.sha256(paths.QUESTIONS_PATH.read_bytes()).hexdigest()
    save_split(make_split(questions, sha), paths.SPLITS_PATH, force=force)

    frozen = load_split(paths.SPLITS_PATH)
    types = {q.id: q.question_type for q in questions}
    for name, ids in (("dev", frozen.dev), ("test", frozen.test)):
        counts = Counter(types[i] for i in ids)
        typer.echo(
            f"{name}: {len(ids)}  " + "  ".join(f"{t}={n}" for t, n in sorted(counts.items()))
        )


@app.command("eval")
def evaluate(
    system: str = typer.Option(..., help=f"System to run: {', '.join(SYSTEMS)}."),
    split_name: str = typer.Option("dev", "--split", help="dev or test."),
    allow_test: bool = typer.Option(False, help="Required to run the test split (M7 only)."),
) -> None:
    """Run a system over a frozen split, score it, and save the result to eval/results/."""
    if system not in SYSTEMS:
        raise typer.BadParameter(f"unknown system {system!r}")
    try:
        questions = select_questions(
            load_questions(paths.QUESTIONS_PATH),
            load_split(paths.SPLITS_PATH),
            split_name,
            allow_test=allow_test,
        )
    except SplitLockedError as e:
        typer.echo(f"Refused: {e}", err=True)
        raise typer.Exit(1) from e
    result = run_system(SYSTEMS[system](), questions, split_name)
    path = save_result(result)

    m = result["metrics"]
    r, num = m["retrieval"], m["numeric_correct"]
    typer.echo(f"{system} on {split_name} ({m['n']} questions) -> {path.relative_to(paths.ROOT)}")
    typer.echo("  " + "  ".join(f"{k}={v['mean']:.3f}" for k, v in r.items()))
    if num["n"]:
        typer.echo(
            f"  numeric correct {num['mean']:.3f} "
            f"[{num['ci_low']:.3f}, {num['ci_high']:.3f}] on {num['n']} numeric questions"
        )
    typer.echo(
        f"  abstention rate {m['abstention_rate']:.3f}  cost ${m['cost_usd_total']:.4f}  "
        f"latency p50 {m['latency_ms']['p50']:.0f} ms, p95 {m['latency_ms']['p95']:.0f} ms"
    )


@app.command()
def budget() -> None:
    """Show LLM spend from the ledger and what remains before the hard stop."""
    ledger = Ledger(paths.LEDGER_PATH)
    by_model: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0])
    for e in ledger.entries():
        row = by_model[f"{e.get('provider')}/{e.get('model')}"]
        row[0] += 1
        row[1] += bool(e.get("cache_hit"))
        row[2] += float(e.get("cost_usd", 0.0))
    for model, (calls, hits, cost) in sorted(by_model.items()):
        typer.echo(f"{model}: {int(calls)} calls, {int(hits)} cache hits, ${cost:.4f}")
    spent = ledger.total_spend()
    typer.echo(
        f"Total ${spent:.4f} of ${HARD_STOP_USD:.2f} hard stop; ${HARD_STOP_USD - spent:.4f} left"
    )
