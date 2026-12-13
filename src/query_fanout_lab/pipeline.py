"""The four stages. Each one reads work from the database and writes its result back.

1. plan     big model splits a question into short search queries (structured JSON output)
2. fetch    N workers take sub-queries from the queue: fetch Wikipedia, small model summarises
3. collate  big model writes the final answer from the short summaries
4. baseline big model alone reads the raw fetched text and answers (the comparison)
"""

import asyncio
import json
import time
import warnings

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6}},
    "required": ["queries"],
}

PLAN_SYSTEM = (
    "Split the user's question into independent Wikipedia lookups, one per thing to look up. "
    "Each query is the name of a Wikipedia page, such as 'Mount Everest' or 'Statue of Liberty', "
    "not a sentence or a question. At most {n} queries. Reply as JSON."
)
SUMMARISE_SYSTEM = (
    "Copy the facts from the text that are relevant to the search query (names, dates, numbers), "
    "in at most 3 sentences. Do not add anything that is not in the text. "
    "If the text has nothing relevant, reply exactly: Nothing relevant."
)
ANSWER_SYSTEM = (
    "Answer the question using only the material given. If a fact is not in the material, "
    "say it was not found. Do not use outside knowledge. Be brief: at most 5 sentences."
)


class LookupCache:
    """Remembers the fetched text and its summary for each search query.

    A repeated lookup (same query again, later in a chat) then costs no fetch and no small-model
    tokens. The summary was written for the first question that used the query, so it can miss
    facts a later question needs from the same page.
    """

    def __init__(self):
        self.items: dict[str, tuple[str, str]] = {}
        self.hits = 0

    def get(self, query: str):
        item = self.items.get(query.casefold())
        if item:
            self.hits += 1
        return item

    def put(self, query: str, text: str, summary: str) -> None:
        self.items[query.casefold()] = (text, summary)


def parse_plan(content: str, question: str, max_n: int) -> list[str]:
    """Read the planner's JSON. On bad output, fall back to the whole question as one query."""
    try:
        raw = json.loads(content).get("queries", [])
    except (ValueError, AttributeError):
        raw = []
    queries, seen = [], set()
    for item in raw:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if item and item.casefold() not in seen:
            seen.add(item.casefold())
            queries.append(item)
    return queries[:max_n] or [question]


async def plan_all(llm, big_model, store, max_subqueries=5, concurrency=4) -> None:
    gate = asyncio.Semaphore(concurrency)

    async def plan_one(q):
        async with gate:
            start = time.perf_counter()
            try:
                content, tokens = await llm.ask(
                    big_model, PLAN_SYSTEM.format(n=max_subqueries), q["text"], fmt=PLAN_SCHEMA
                )
            except Exception as exc:  # timeout or server error: use the question as one query
                warnings.warn(f"planner failed for question {q['id']}: {type(exc).__name__}: {exc}")
                content, tokens = "", 0
            store.set_plan(q["id"], parse_plan(content, q["text"], max_subqueries),
                           tokens, time.perf_counter() - start)

    await asyncio.gather(*(plan_one(q) for q in store.questions_with_status("new")))


async def _fetch_worker(llm, small_model, source, store, cache=None) -> None:
    while True:
        sub = store.claim_subquery()
        if sub is None:
            return
        start = time.perf_counter()
        try:
            cached = cache.get(sub["query"]) if cache is not None else None
            if cached:
                text, summary = cached
                store.finish_subquery(sub["id"], "done", text, summary, 0, time.perf_counter() - start)
                continue
            text = await source.fetch(sub["query"])
            if text:
                summary, tokens = await llm.ask(
                    small_model, SUMMARISE_SYSTEM, f"Search query: {sub['query']}\n\nText:\n{text}"
                )
            else:
                summary, tokens = "Nothing relevant.", 0
            store.finish_subquery(sub["id"], "done", text, summary, tokens, time.perf_counter() - start)
            if cache is not None and text:
                cache.put(sub["query"], text, summary)
        except Exception as exc:  # one bad sub-query must not stop the run
            store.finish_subquery(sub["id"], "failed", None, None, 0, time.perf_counter() - start,
                                  error=f"{type(exc).__name__}: {exc}")


async def fetch_all(llm, small_model, source, store, workers=4, cache=None) -> None:
    await asyncio.gather(*(_fetch_worker(llm, small_model, source, store, cache) for _ in range(workers)))


async def collate_all(llm, big_model, store, concurrency=4) -> None:
    gate = asyncio.Semaphore(concurrency)

    async def collate_one(q):
        async with gate:
            notes = "\n".join(
                f"- {s['query']}: {s['summary'] or '(source failed)'}"
                for s in store.question_subqueries(q["id"])
            )
            start = time.perf_counter()
            try:
                answer, tokens = await llm.ask(
                    big_model, ANSWER_SYSTEM, f"Question: {q['text']}\n\nNotes:\n{notes}"
                )
            except Exception as exc:
                warnings.warn(f"collate failed for question {q['id']}: {type(exc).__name__}: {exc}")
                return  # stays 'planned'; a rerun tries again
            store.set_answer(q["id"], answer, tokens, time.perf_counter() - start)

    await asyncio.gather(*(collate_one(q) for q in store.questions_ready_to_collate()))


async def baseline_all(llm, big_model, store, concurrency=4) -> None:
    gate = asyncio.Semaphore(concurrency)

    async def baseline_one(q):
        async with gate:
            sources = "\n\n".join(
                f"[{s['query']}]\n{s['source_text']}"
                for s in store.question_subqueries(q["id"]) if s["source_text"]
            )
            start = time.perf_counter()
            try:
                answer, tokens = await llm.ask(
                    big_model, ANSWER_SYSTEM, f"Question: {q['text']}\n\nSources:\n{sources}"
                )
            except Exception as exc:
                warnings.warn(f"baseline failed for question {q['id']}: {type(exc).__name__}: {exc}")
                return
            store.set_baseline(q["id"], answer, tokens, time.perf_counter() - start)

    await asyncio.gather(*(baseline_one(q) for q in store.questions_needing_baseline()))


async def run_pipeline(llm, big_model, small_model, source, store, workers=4,
                       max_subqueries=5, baseline=True, cache=None) -> dict:
    """Run all stages. Safe to call again after a crash: each stage only does unfinished work."""
    store.reset_running()
    times = {}
    for name, stage in (
        ("plan_s", lambda: plan_all(llm, big_model, store, max_subqueries, workers)),
        ("fetch_s", lambda: fetch_all(llm, small_model, source, store, workers, cache)),
        ("collate_s", lambda: collate_all(llm, big_model, store, workers)),
        ("baseline_s", (lambda: baseline_all(llm, big_model, store, workers)) if baseline else None),
    ):
        if stage is None:
            continue
        start = time.perf_counter()
        await stage()
        times[name] = round(time.perf_counter() - start, 1)
    return times
