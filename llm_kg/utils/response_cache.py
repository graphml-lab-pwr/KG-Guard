import json
import sqlite3
from pathlib import Path


class ResponseCache:
    """SQLite cache keyed on (dataset, subset, example_id, run_idx) -> (reasoning, answers, triples).

    Uses autocommit + WAL mode for crash safety. Each put() is immediately durable.
    answers/triples stored as JSON lists, inspectable with any SQLite browser.
    """

    def __init__(self, db_path: str | Path) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS responses (
                dataset TEXT,
                subset TEXT,
                example_id INTEGER,
                run_idx INTEGER,
                reasoning TEXT,
                answers TEXT,
                triples TEXT,
                PRIMARY KEY (dataset, subset, example_id, run_idx)
            )
        """)

    def get(
        self, dataset: str, subset: str, example_id: int, run_idx: int
    ) -> tuple[str | None, list[str], list[str]] | None:
        row = self._conn.execute(
            "SELECT reasoning, answers, triples FROM responses WHERE dataset=? AND subset=? AND example_id=? AND run_idx=?",
            (dataset, subset, example_id, run_idx),
        ).fetchone()
        if row is None:
            return None
        reasoning, answers_json, triples_json = row
        return reasoning, json.loads(answers_json), json.loads(triples_json)

    def put(
        self,
        dataset: str,
        subset: str,
        example_id: int,
        run_idx: int,
        reasoning: str | None,
        answers: list[str],
        triples: list[str],
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?, ?)",
            (dataset, subset, example_id, run_idx, reasoning, json.dumps(answers), json.dumps(triples)),
        )

    def count(self, dataset: str | None = None, subset: str | None = None) -> int:
        if dataset and subset:
            return self._conn.execute(
                "SELECT count(*) FROM responses WHERE dataset=? AND subset=?", (dataset, subset)
            ).fetchone()[0]
        if dataset:
            return self._conn.execute("SELECT count(*) FROM responses WHERE dataset=?", (dataset,)).fetchone()[0]
        return self._conn.execute("SELECT count(*) FROM responses").fetchone()[0]

    def close(self) -> None:
        self._conn.close()
