"""Compare query fan-out (big planner + small workers) with the big model alone.

Examples:
    PYTHONPATH=src python scripts/run_fanout.py --fresh --n 4          # quick check
    PYTHONPATH=src python scripts/run_fanout.py --fresh --n 12         # all questions
    # Ctrl+C part-way, then run without --fresh to resume:
    PYTHONPATH=src python scripts/run_fanout.py
"""

import argparse
import asyncio
import os

import ollama

from query_fanout_lab.llm import LLM
from query_fanout_lab.metrics import summarize
from query_fanout_lab.pipeline import run_pipeline
from query_fanout_lab.questions import QUESTIONS
from query_fanout_lab.store import Store
from query_fanout_lab.wikipedia import WikipediaSource


async def main(args) -> None:
    if args.fresh and os.path.exists(args.db):
        os.remove(args.db)
    store = Store(args.db)
    if store.question_count() == 0:
        store.add_questions(QUESTIONS[: args.n])
        print(f"Queued {min(args.n, len(QUESTIONS))} questions in {args.db}")
    else:
        print(f"Found {store.question_count()} questions in {args.db}; resuming unfinished work")

    client = ollama.AsyncClient()
    llm = LLM(client, timeout_s=args.timeout, num_ctx=args.num_ctx)
    for model in (args.big_model, args.small_model):  # load both models before timing
        await llm.ask(model, "Reply briefly.", "hi")

    source = WikipediaSource(contact=args.contact, pages=args.pages, max_chars=args.max_chars)
    times = await run_pipeline(
        llm, args.big_model, args.small_model, source, store,
        workers=args.workers, max_subqueries=args.max_subqueries, baseline=not args.no_baseline,
    )

    print("\nPhase wall time (seconds, this run):", times)
    for key, value in summarize(store.all_questions(), store.all_subqueries(), args.ratio).items():
        print(f"{key:22}{value}")
    failed = [s for s in store.all_subqueries() if s["status"] == "failed"]
    if failed:
        print(f"\nWARNING: {len(failed)} of {len(store.all_subqueries())} lookups failed, so these numbers "
              f"are not a fair comparison.\n  first error: {failed[0]['error'].splitlines()[0][:150]}\n"
              "  Fix the cause, then rerun with --fresh.")
    print("\nSample answers (first question):")
    first = store.all_questions()[0]
    print("  fan-out :", (first["answer"] or "").strip()[:300])
    print("  baseline:", (first["baseline_answer"] or "").strip()[:300])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--big-model", default="qwen3:8b")
    parser.add_argument("--small-model", default="qwen3:1.7b")
    parser.add_argument("--db", default="fanout.db")
    parser.add_argument("--n", type=int, default=12, help="questions to queue if the database is empty")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-subqueries", type=int, default=5)
    parser.add_argument("--pages", type=int, default=1, help="Wikipedia pages fetched per sub-query")
    parser.add_argument("--max-chars", type=int, default=2500, help="characters fetched per sub-query")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per model call")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--contact", default=os.environ.get("WIKI_CONTACT"),
                        help="URL or email for the Wikipedia User-Agent (required by Wikimedia); or set WIKI_CONTACT")
    parser.add_argument("--ratio", type=float, default=0.2, help="small-model cost relative to big (assumption)")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="delete the database first")
    args = parser.parse_args()
    if not args.contact:
        parser.error("give --contact (your repo URL or email) or set WIKI_CONTACT; Wikimedia requires it")
    asyncio.run(main(args))
