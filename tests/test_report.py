import asyncio
from html.parser import HTMLParser

import pytest
from fakes import FakeClient, FakeSource

from query_fanout_lab.llm import LLM
from query_fanout_lab.pipeline import run_pipeline
from query_fanout_lab.report import (bar_path, build_html, invented_rate, load_run, nice_scale,
                                     saved_at, spread)
from query_fanout_lab.store import Store

QUESTIONS = [
    ("Who wrote Hamlet and who wrote Emma?", ["Hamlet"]),
    ("When did Apollo 11 land and when was <b>Sputnik</b> launched?", ["Apollo"]),
]


def make_db(path, baseline=True):
    store = Store(str(path))
    store.add_questions(QUESTIONS)
    asyncio.run(run_pipeline(LLM(FakeClient()), "big", "small", FakeSource(), store, baseline=baseline))
    return str(path)


class Balanced(HTMLParser):
    """Counts opening and closing svg tags, to catch a broken chart."""
    def __init__(self):
        super().__init__()
        self.depth = 0
        self.max_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "svg":
            self.depth += 1
            self.max_depth += 1

    def handle_endtag(self, tag):
        if tag == "svg":
            self.depth -= 1


def test_load_run_labels_and_stats(tmp_path):
    run = load_run(make_db(tmp_path / "fanout-4b.db"))
    assert run["label"] == "4b"
    assert run["stats"]["questions_compared"] == 2
    assert len(run["questions"]) == 2


def test_run_without_baseline_is_skipped(tmp_path):
    assert load_run(make_db(tmp_path / "fanout-x.db", baseline=False)) is None


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_run(str(tmp_path / "nope.db"))


def test_saved_at_matches_the_summary(tmp_path):
    stats = load_run(make_db(tmp_path / "fanout-a.db"))["stats"]
    for ratio, key in ((0.2, "saved_pct_if_ratio_0.2"), (0.5, "saved_pct_if_ratio_0.5"), (1.0, "saved_pct_if_ratio_1.0")):
        assert saved_at(stats, ratio) == pytest.approx(stats[key], abs=0.06)
    assert saved_at(stats, stats["break_even_ratio"]) == pytest.approx(0, abs=1.0)  # the ratio is rounded to 2 decimals


def test_build_html_has_every_run_and_valid_charts(tmp_path):
    runs = [load_run(make_db(tmp_path / "fanout-1.7b.db")), load_run(make_db(tmp_path / "fanout-4b.db"))]
    page = build_html(runs)
    parser = Balanced()
    parser.feed(page)
    assert parser.depth == 0 and parser.max_depth == 5  # one line chart + four bar charts
    for label in ("1.7b", "4b", "Break-even ratio", "Table view"):
        assert label in page
    assert "<script" not in page


def test_question_text_is_escaped(tmp_path):
    page = build_html([load_run(make_db(tmp_path / "fanout-a.db"))])
    assert "<b>Sputnik</b>" not in page and "&lt;b&gt;Sputnik" in page


def test_build_html_needs_a_run():
    with pytest.raises(ValueError):
        build_html([])


def test_invented_rate():
    assert invented_rate({"summaries_checked": 0, "summaries_with_invented_numbers": 0}) == 0.0
    assert invented_rate({"summaries_checked": 36, "summaries_with_invented_numbers": 9}) == 25.0


def test_helpers():
    lo, hi, ticks = nice_scale(-28, 93)
    assert lo <= -28 and hi >= 93 and ticks[0] == lo and ticks[-1] == hi
    assert spread([100, 102, 104], gap=15) == [100, 115, 130]
    assert spread([10, 200], gap=15) == [10, 200]
    assert bar_path(0, 0, 10, 0).startswith("M")  # a zero-height bar does not crash
