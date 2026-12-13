import re


def unsupported_numbers(summary: str | None, source: str | None) -> list[str]:
    """Numbers (2+ digits) in a summary that do not appear in the text it was made from.

    A summary should only copy facts from its source, so any such number was invented
    (or changed) by the model. This is a cheap hallucination check for small-model summaries.
    """
    source_plain = (source or "").replace(",", "")
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", summary or "")
    numbers = {n.replace(",", "") for n in found}
    return sorted(n for n in numbers if len(n.replace(".", "")) >= 2 and n not in source_plain)


def score(answer: str | None, keywords: list[str]) -> float:
    """Share of keywords found in the answer, ignoring case."""
    if not answer or not keywords:
        return 0.0
    text = answer.casefold()
    return sum(k.casefold() in text for k in keywords) / len(keywords)


def summarize(questions: list[dict], subqueries: list[dict], small_cost_ratio: float = 0.2) -> dict:
    """Compare fan-out with the big model alone.

    Only questions that have BOTH answers are counted, so the two sides see the same questions.
    cost_units = big tokens + small tokens * small_cost_ratio. The ratio is an assumption
    (roughly the parameter ratio of the small to the big model), not a real price.
    """
    both = [q for q in questions if q["status"] == "answered" and q["baseline_answer"] is not None]
    ids = {q["id"] for q in both}
    subs = [s for s in subqueries if s["question_id"] in ids]
    n = len(both)
    if n == 0:
        return {"questions_compared": 0}

    fan_big = sum(q["plan_tokens"] + q["collate_tokens"] for q in both)
    fan_small = sum(s["small_tokens"] for s in subs)
    fan_cost = fan_big + fan_small * small_cost_ratio
    base_big = sum(q["baseline_tokens"] for q in both)

    def saved_pct(ratio: float) -> float:
        cost = fan_big + fan_small * ratio
        return round(100 * (1 - cost / base_big), 1) if base_big else 0.0

    return {
        "questions_compared": n,
        "avg_subqueries": round(len(subs) / n, 1),
        "failed_subqueries": sum(s["status"] == "failed" for s in subs),
        "summaries_with_invented_numbers": sum(
            bool(unsupported_numbers(s["summary"], s["source_text"])) for s in subs if s["source_text"]
        ),
        "summaries_checked": sum(1 for s in subs if s["source_text"]),
        "fanout_big_tokens": fan_big,
        "fanout_small_tokens": fan_small,
        "fanout_cost_units": round(fan_cost),
        "baseline_big_tokens": base_big,
        "baseline_cost_units": base_big,
        "cost_saved_pct": round(100 * (1 - fan_cost / base_big), 1) if base_big else 0.0,
        "saved_pct_if_ratio_0.2": saved_pct(0.2),
        "saved_pct_if_ratio_0.5": saved_pct(0.5),
        "saved_pct_if_ratio_1.0": saved_pct(1.0),
        "break_even_ratio": round((base_big - fan_big) / fan_small, 2) if fan_small else None,
        "big_tokens_saved_pct": round(100 * (1 - fan_big / base_big), 1) if base_big else 0.0,
        "fanout_score": round(sum(score(q["answer"], q["keywords"]) for q in both) / n, 2),
        "baseline_score": round(sum(score(q["baseline_answer"], q["keywords"]) for q in both) / n, 2),
        "plan_s_total": round(sum(q["plan_s"] for q in both), 1),
        "fetch_s_total": round(sum(s["elapsed_s"] for s in subs), 1),
        "collate_s_total": round(sum(q["collate_s"] for q in both), 1),
        "baseline_s_total": round(sum(q["baseline_s"] for q in both), 1),
    }
