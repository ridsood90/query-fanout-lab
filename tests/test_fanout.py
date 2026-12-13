import asyncio

import pytest
from fakes import Crash, FakeClient, FakeSource

from query_fanout_lab.chatbot import MAX_HISTORY, ask, page_title, standalone_question
from query_fanout_lab.llm import LLM
from query_fanout_lab.metrics import score, summarize, unsupported_numbers
from query_fanout_lab.pipeline import LookupCache, parse_plan, run_pipeline
from query_fanout_lab.store import Store
import httpx

from query_fanout_lab.wikipedia import WikipediaSource, parse_extracts, retry_wait, user_agent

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
    expected = round((stats["baseline_big_tokens"] - stats["fanout_big_tokens"]) / stats["fanout_small_tokens"], 2)
    assert stats["break_even_ratio"] == expected
    assert stats["saved_pct_if_ratio_0.2"] > stats["saved_pct_if_ratio_0.5"] > stats["saved_pct_if_ratio_1.0"]


def test_summarize_with_nothing_compared():
    assert summarize(make_store().all_questions(), [], 0.2) == {"questions_compared": 0}


# --- chat ---

def chat(message, history=(), client=None, source=None, compare=False):
    client = client or FakeClient()
    source = source or FakeSource()
    llm = LLM(client)
    turn = asyncio.run(ask(llm, "big", "small", source, message, history, compare=compare))
    return turn, client, source


def test_chat_turn_answers_and_reports():
    turn, client, source = chat("Who wrote Hamlet and who wrote Emma?")
    assert turn["standalone"] == turn["message"]  # no history, so no rewrite call
    assert len(turn["queries"]) == 2
    assert turn["answer"] and not turn["answer"].startswith("(no answer")
    assert turn["big_tokens"] > 0 and turn["small_tokens"] > 0
    assert client.models_used.count("big") == 2  # plan + collate, no baseline
    assert "baseline_big_tokens" not in turn


def test_chat_follow_up_is_rewritten_with_history():
    history = [("Who wrote Hamlet?", "Shakespeare wrote Hamlet.")]
    turn, client, _ = chat("When was it written", history)
    assert turn["standalone"] == "When was it written (rewritten)"
    assert client.models_used.count("big") == 3  # rewrite + plan + collate


def test_rewrite_uses_only_recent_history_and_survives_errors():
    history = [(f"q{i}", f"a{i}") for i in range(10)]
    seen = {}

    class Spy(FakeClient):
        async def chat(self, model, messages, **kwargs):
            seen["prompt"] = messages[-1]["content"]
            return await super().chat(model, messages, **kwargs)

    asyncio.run(standalone_question(LLM(Spy()), "big", history, "and then?"))
    assert seen["prompt"].count("Q: ") == MAX_HISTORY
    assert "q9" in seen["prompt"] and "q0" not in seen["prompt"]

    class Broken:
        async def chat(self, *args, **kwargs):
            raise ConnectionError("down")

    assert asyncio.run(standalone_question(LLM(Broken()), "big", history, "and then?")) == ("and then?", 0)


def test_chat_compare_adds_baseline_tokens():
    turn, client, _ = chat("Who wrote Hamlet and who wrote Emma?", compare=True)
    assert turn["baseline_big_tokens"] > turn["big_tokens"]  # long sources cost more to read raw
    assert client.models_used.count("big") == 3


def test_chat_reports_failed_lookups_and_still_answers():
    turn, _, _ = chat("Who wrote Hamlet and who wrote Emma?", source=FakeSource(fail_on="Emma"))
    assert turn["failed"] == 1
    assert turn["answer"]


def test_page_title():
    assert page_title("Mount Everest: is a mountain") == "Mount Everest"
    assert page_title("no title here " * 20) is None
    assert page_title(None) is None


def test_chat_memory_skips_repeat_lookups():
    cache, source, llm = LookupCache(), FakeSource(), LLM(FakeClient())
    message = "Who wrote Hamlet and who wrote Emma?"
    first = asyncio.run(ask(llm, "big", "small", source, message, cache=cache))
    fetched = len(source.queries)
    second = asyncio.run(ask(llm, "big", "small", source, message, cache=cache))
    assert first["cached_lookups"] == 0 and first["small_tokens"] > 0
    assert len(source.queries) == fetched  # nothing fetched a second time
    assert second["cached_lookups"] == len(second["queries"])
    assert second["small_tokens"] == 0
    assert second["answer"] == first["answer"]


def test_chat_without_memory_fetches_again():
    source, llm = FakeSource(), LLM(FakeClient())
    message = "Who wrote Hamlet and who wrote Emma?"
    asyncio.run(ask(llm, "big", "small", source, message))
    asyncio.run(ask(llm, "big", "small", source, message))
    assert len(source.queries) == 4


def test_failed_lookups_are_not_remembered():
    cache = LookupCache()
    asyncio.run(ask(LLM(FakeClient()), "big", "small", FakeSource(fail_on="Emma"),
                    "Who wrote Hamlet and who wrote Emma?", cache=cache))
    assert list(cache.items) == ["who wrote hamlet"]


# --- Wikipedia client rules ---

PAGE = {"query": {"pages": {"1": {"title": "K2", "index": 1, "extract": "K2 is a mountain."}}}}


def source_with(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    return WikipediaSource(client=client, sleep=fake_sleep, **kwargs), waits


def test_user_agent_contains_the_contact():
    assert "me@example.org" in user_agent("me@example.org")
    with pytest.raises(ValueError):
        WikipediaSource()  # no contact and no client


def test_429_waits_for_retry_after_then_succeeds():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json=PAGE)

    source, waits = source_with(handler)
    assert asyncio.run(source.fetch("K2")) == "K2: K2 is a mountain."
    assert waits == [7.0, 7.0]


def test_backoff_without_retry_after_and_final_failure():
    source, waits = source_with(lambda request: httpx.Response(429), retries=3)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(source.fetch("K2"))
    assert waits == [1.0, 2.0, 4.0]  # doubles each time, no wait after the last try


def test_retry_wait_is_capped_and_ignores_dates():
    assert retry_wait(httpx.Response(429, headers={"Retry-After": "999"}), 1.0) == 30.0
    assert retry_wait(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), 2.0) == 2.0


def test_never_more_than_two_requests_at_once():
    state = {"now": 0, "peak": 0}

    async def handler(request):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return httpx.Response(200, json=PAGE)

    source, _ = source_with(handler, max_concurrent=2)

    async def many():
        await asyncio.gather(*(source.fetch(f"q{i}") for i in range(8)))

    asyncio.run(many())
    assert state["peak"] == 2
