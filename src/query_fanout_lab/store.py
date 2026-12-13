"""SQLite storage. Every stage writes its result here, so a restart picks up where it stopped.

question status:  new -> planned -> answered
subquery status:  pending -> running -> done | failed
"""

import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    keywords TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new',
    plan_tokens INTEGER NOT NULL DEFAULT 0,
    plan_s REAL NOT NULL DEFAULT 0,
    answer TEXT,
    collate_tokens INTEGER NOT NULL DEFAULT 0,
    collate_s REAL NOT NULL DEFAULT 0,
    baseline_answer TEXT,
    baseline_tokens INTEGER NOT NULL DEFAULT 0,
    baseline_s REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS subqueries (
    id INTEGER PRIMARY KEY,
    question_id INTEGER NOT NULL,
    query TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    source_text TEXT,
    summary TEXT,
    small_tokens INTEGER NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0,
    error TEXT
);
"""


class Store:
    def __init__(self, path: str = "fanout.db"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # --- questions ---
    def add_questions(self, items: list[tuple[str, list[str]]]) -> None:
        self.db.executemany(
            "INSERT INTO questions (text, keywords) VALUES (?, ?)",
            [(text, json.dumps(keywords)) for text, keywords in items],
        )
        self.db.commit()

    def question_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM questions").fetchone()[0]

    def _question(self, row) -> dict:
        question = dict(row)
        question["keywords"] = json.loads(question["keywords"])
        return question

    def all_questions(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM questions ORDER BY id").fetchall()
        return [self._question(r) for r in rows]

    def questions_with_status(self, status: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM questions WHERE status = ? ORDER BY id", (status,)
        ).fetchall()
        return [self._question(r) for r in rows]

    def questions_ready_to_collate(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM questions q WHERE q.status = 'planned' AND NOT EXISTS ("
            "  SELECT 1 FROM subqueries s WHERE s.question_id = q.id "
            "  AND s.status IN ('pending', 'running')) ORDER BY q.id"
        ).fetchall()
        return [self._question(r) for r in rows]

    def questions_needing_baseline(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM questions WHERE status = 'answered' AND baseline_answer IS NULL ORDER BY id"
        ).fetchall()
        return [self._question(r) for r in rows]

    # --- planning ---
    def set_plan(self, question_id: int, queries: list[str], tokens: int, elapsed_s: float) -> None:
        """Save the plan and its sub-queries together, so a crash never leaves half a plan."""
        with self.db:
            self.db.executemany(
                "INSERT INTO subqueries (question_id, query) VALUES (?, ?)",
                [(question_id, q) for q in queries],
            )
            self.db.execute(
                "UPDATE questions SET status = 'planned', plan_tokens = ?, plan_s = ? WHERE id = ?",
                (tokens, elapsed_s, question_id),
            )

    # --- sub-query queue ---
    def claim_subquery(self) -> dict | None:
        """Take the next pending sub-query and mark it running, in one statement."""
        row = self.db.execute(
            "UPDATE subqueries SET status = 'running' "
            "WHERE id = (SELECT id FROM subqueries WHERE status = 'pending' ORDER BY id LIMIT 1) "
            "RETURNING *"
        ).fetchone()
        self.db.commit()
        return dict(row) if row else None

    def reset_running(self) -> int:
        """After a crash or Ctrl+C, sub-queries left 'running' go back to 'pending'."""
        cur = self.db.execute("UPDATE subqueries SET status = 'pending' WHERE status = 'running'")
        self.db.commit()
        return cur.rowcount

    def finish_subquery(self, sub_id, status, source_text=None, summary=None,
                        small_tokens=0, elapsed_s=0.0, error=None) -> None:
        self.db.execute(
            "UPDATE subqueries SET status = ?, source_text = ?, summary = ?, small_tokens = ?, "
            "elapsed_s = ?, error = ? WHERE id = ?",
            (status, source_text, summary, small_tokens, elapsed_s, error, sub_id),
        )
        self.db.commit()

    def question_subqueries(self, question_id: int) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM subqueries WHERE question_id = ? ORDER BY id", (question_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def all_subqueries(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM subqueries ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    # --- answers ---
    def set_answer(self, question_id: int, answer: str, tokens: int, elapsed_s: float) -> None:
        self.db.execute(
            "UPDATE questions SET status = 'answered', answer = ?, collate_tokens = ?, "
            "collate_s = ? WHERE id = ?",
            (answer, tokens, elapsed_s, question_id),
        )
        self.db.commit()

    def set_baseline(self, question_id: int, answer: str, tokens: int, elapsed_s: float) -> None:
        self.db.execute(
            "UPDATE questions SET baseline_answer = ?, baseline_tokens = ?, baseline_s = ? WHERE id = ?",
            (answer, tokens, elapsed_s, question_id),
        )
        self.db.commit()

    def counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT status, COUNT(*) AS n FROM subqueries GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}
