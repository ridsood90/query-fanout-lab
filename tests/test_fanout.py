import asyncio

import pytest
from fakes import Crash, FakeClient, FakeSource

from query_fanout_lab.llm import LLM
from query_fanout_lab.metrics import score, summarize, unsupported_numbers
from query_fanout_lab.pipeline import parse_plan, run_pipeline
from query_fanout_lab.store import Store
from query_fanout_lab.wikipedia import parse_extracts

QUESTIONS = [
    ("Who wrote Hamlet and who wrote Emma?", ["Hamlet"]),
    ("When did Apollo 11 land and when was Sputnik launched?", ["Apollo"]),
    ("Which is larger Jupiter or Mars?", ["Jupiter"]),
]


def make_store():
    store = Store(":memory:")
    store.add_questions(QUESTIONS)
    return store


def run(store, client=None, source=None, baseline=True, workers=3):
    client = client or FakeClient()
    source = source or FakeSource()
    asyncio.run(run_pipeline(LLM(client), "big", "small", source, store, workers=workers, baseline=baseline))
    return client, source


# --- helpers ---

def test_parse_plan_dedupes_and_caps():
    content = '{"queries": ["a", "A", " b ", "c", "d"]}'
    assert parse_plan(content, "q", 3) == ["a", "b", "c"]


def test_parse_plan_falls_back_to_the_question():
    assert parse_plan("not json", "the question", 5) == ["the question"]
    assert parse_plan('{"queries": []}', "the question", 5) == ["the question"]
    assert parse_plan('{"queries": [1, null]}', "the question", 5) == ["the question"]


def test_parse_extracts_orders_and_cuts():
    data = {"query": {"pages": {
        "2": {"title": "B", "index": 2, "extract": "bbbb" * 100},
        "1": {"title": "A", "index": 1, "extract": "aaaa"},
        "3": {"title": "C", "index": 3, "extract": ""},
    }}}
    text = parse_extracts(data, pages=2, max_chars=100)
    assert text.startswith("A: aaaa")
    assert "B: " in text and len(text) < 200
    assert parse_extracts({}, 2, 100) == ""


def test_score():
    assert score("Hamlet was written by Shakespeare", ["hamlet", "Shakespeare"]) == 1.0
    assert score("Hamlet", ["hamlet", "Emma"]) == 0.5
    assert score(None, ["x"]) == 0.0


def test_unsupported_numbers():
    source = "K2 was first climbed in 1954 by an Italian expedition. It is 8,611 m high."
    assert unsupported_numbers("First climbed in 1954; 8611 m.", source) == []
    assert unsupported_numbers("First climbed in 1953 by George Bell.", source) == ["1953"]
    assert unsupported_numbers("It has 3 sentences.", source) == []  # single digits ignored
    assert unsupported_numbers(None, None) == []


# --- the pipeline ---

def test_pipeline_answers_every_question():
    store = make_store()
    run(store)
    questions = store.all_questions()
    assert all(q["status"] == "answered" for q in questions)
    assert all(q["baseline_answer"] for q in questions)
    assert store.counts() == {"done": len(store.all_subqueries())}
    assert all(len(store.question_subqueries(q["id"])) >= 2 for q in questions[:2])


def test_each_subquery_is_fetched_once():
    store = make_store()
    _, source = run(store, workers=4)
    assert len(source.queries) == len(store.all_subqueries())
    assert len(set(source.queries)) == len(source.queries)


def test_small_model_does_the_summaries_and_big_model_the_rest():
    store = make_store()
    client, _ = run(store)
    assert client.models_used.count("small") == len(store.all_subqueries())
    assert client.models_used.count("big") == 3 * 3  # plan + collate + baseline per question


def test_failed_source_does_not_stop_the_run():
    store = make_store()
    run(store, source=FakeSource(fail_on="Emma"))
    failed = [s for s in store.all_subqueries() if s["status"] == "failed"]
    assert len(failed) == 1 and "ConnectionError" in failed[0]["error"]
    assert all(q["status"] == "answered" for q in store.all_questions())


def test_no_baseline_flag():
    store = make_store()
    run(store, baseline=False)
    assert all(q["baseline_answer"] is None for q in store.all_questions())
    assert all(q["status"] == "answered" for q in store.all_questions())


def test_resume_after_a_crash():
    store = make_store()
    with pytest.raises(Crash):
        run(store, client=FakeClient(crash_on_summary=3), workers=1)
    assert store.counts().get("running") == 1
    assert any(q["status"] == "planned" for q in store.all_questions())

    fresh_client, source = run(store, workers=2)
    done = len(store.all_subqueries())
    assert store.counts() == {"done": done}
    assert fresh_client.summaries == done - 2  # the 2 finished before the crash are not redone
    assert all(q["status"] == "answered" for q in store.all_questions())


def test_planning_is_not_repeated_on_resume():
    store = make_store()
    run(store)
    plans = [q["plan_tokens"] for q in store.all_questions()]
    client, _ = run(store)
    assert client.models_used == []  # nothing left to do
    assert [q["plan_tokens"] for q in store.all_questions()] == plans


# --- metrics ---

def test_fanout_uses_fewer_big_tokens_when_sources_are_long():
    store = make_store()
    run(store, source=FakeSource(text_len=3000))
    stats = summarize(store.all_questions(), store.all_subqueries(), small_cost_ratio=0.2)
    assert stats["questions_compared"] == 3
    assert stats["fanout_big_tokens"] < stats["baseline_big_tokens"]
    assert stats["big_tokens_saved_pct"] > 0
    assert stats["fanout_small_tokens"] > 0
    assert stats["summaries_checked"] == len(store.all_subqueries())
    assert stats["summaries_with_invented_numbers"] == 0


def test_summarize_with_nothing_compared():
    assert summarize(make_store().all_questions(), [], 0.2) == {"questions_compared": 0}
