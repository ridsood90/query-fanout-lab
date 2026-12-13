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

    return {
        "questions_compared": n,
        "avg_subqueries": round(len(subs) / n, 1),
        "failed_subqueries": sum(s["status"] == "failed" for s in subs),
        "fanout_big_tokens": fan_big,
        "fanout_small_tokens": fan_small,
        "fanout_cost_units": round(fan_cost),
        "baseline_big_tokens": base_big,
        "baseline_cost_units": base_big,
        "cost_saved_pct": round(100 * (1 - fan_cost / base_big), 1) if base_big else 0.0,
        "big_tokens_saved_pct": round(100 * (1 - fan_big / base_big), 1) if base_big else 0.0,
        "fanout_score": round(sum(score(q["answer"], q["keywords"]) for q in both) / n, 2),
        "baseline_score": round(sum(score(q["baseline_answer"], q["keywords"]) for q in both) / n, 2),
        "plan_s_total": round(sum(q["plan_s"] for q in both), 1),
        "fetch_s_total": round(sum(s["elapsed_s"] for s in subs), 1),
        "collate_s_total": round(sum(q["collate_s"] for q in both), 1),
        "baseline_s_total": round(sum(q["baseline_s"] for q in both), 1),
    }
