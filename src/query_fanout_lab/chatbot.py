"""One chat turn: make the message a standalone question, then run the fan-out pipeline on it."""

import time

from .pipeline import run_pipeline
from .store import Store

MAX_HISTORY = 3  # earlier question/answer pairs the rewrite step can see
MAX_ANSWER_CHARS = 300  # each earlier answer is cut to this length before it is shown to the model

REWRITE_SYSTEM = (
    "Rewrite the user's latest message as one standalone question that makes sense without the "
    "conversation. Replace pronouns and references like 'it' or 'that one' with the names they "
    "mean. If the message is already standalone, return it unchanged. Reply with the question only."
)


async def standalone_question(llm, big_model, history, message) -> tuple[str, int]:
    """Return (question, tokens used). With no history, or if the model fails, the message as is."""
    if not history:
        return message, 0
    conversation = "\n".join(
        f"Q: {q}\nA: {a[:MAX_ANSWER_CHARS]}" for q, a in history[-MAX_HISTORY:]
    )
    try:
        text, tokens = await llm.ask(
            big_model, REWRITE_SYSTEM, f"Conversation:\n{conversation}\n\nLatest message: {message}"
        )
    except Exception:
        return message, 0
    lines = text.strip().splitlines()
    rewritten = lines[0].strip().strip('"') if lines else ""
    return (rewritten or message), tokens


def page_title(source_text: str | None) -> str | None:
    """Fetched text starts with 'Title: intro'. Return the title, if it looks like one."""
    head = (source_text or "").split(": ", 1)[0].strip()
    return head if 0 < len(head) <= 80 else None


async def ask(llm, big_model, small_model, source, message, history=(), workers=4,
              max_subqueries=5, compare=False, cache=None) -> dict:
    """Answer one chat message with fan-out. Uses a throw-away in-memory database per turn."""
    start = time.perf_counter()
    question, rewrite_tokens = await standalone_question(llm, big_model, list(history), message)

    hits_before = cache.hits if cache is not None else 0
    store = Store(":memory:")
    store.add_questions([(question, [])])
    await run_pipeline(llm, big_model, small_model, source, store, workers=workers,
                       max_subqueries=max_subqueries, baseline=compare, cache=cache)
    row = store.all_questions()[0]
    subs = store.all_subqueries()

    result = {
        "message": message,
        "standalone": question,
        "answer": (row["answer"] or "").strip() or "(no answer: a model call failed, try again)",
        "queries": [s["query"] for s in subs],
        "pages": [t for t in (page_title(s["source_text"]) for s in subs) if t],
        "cached_lookups": (cache.hits - hits_before) if cache is not None else 0,
        "failed": sum(s["status"] == "failed" for s in subs),
        "summaries": [s["summary"] for s in subs],
        "big_tokens": rewrite_tokens + row["plan_tokens"] + row["collate_tokens"],
        "small_tokens": sum(s["small_tokens"] for s in subs),
        "seconds": round(time.perf_counter() - start, 1),
    }
    if compare:
        result["baseline_answer"] = row["baseline_answer"]
        # The big model alone also needs the standalone question, so it pays for the rewrite too.
        result["baseline_big_tokens"] = row["baseline_tokens"] + rewrite_tokens
    return result
