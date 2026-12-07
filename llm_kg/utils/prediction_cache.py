import hashlib
import json
import sqlite3
from pathlib import Path


class PredictionCache:
    def __init__(self, db_path: str | Path) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                cache_key TEXT PRIMARY KEY,
                scores TEXT
            )
        """)

    @staticmethod
    def make_key(
        model_name: str, qa_method_llm_name: str | None, prompt: str, question: str, answers: list[str], context: dict
    ) -> str:
        payload = json.dumps(
            {
                "model": model_name,
                "qa_method_llm_name": qa_method_llm_name,
                "prompt": prompt,
                "question": question,
                "answers": answers,
                "context": context,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> list[float] | None:
        row = self._conn.execute("SELECT scores FROM predictions WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, scores: list[float]) -> None:
        self._conn.execute("INSERT OR REPLACE INTO predictions VALUES (?, ?)", (key, json.dumps(scores)))

    def close(self) -> None:
        self._conn.close()


class AnswerNodesCache:
    """SQLite cache for answer-node marking, keyed on a hash of (model, temperature, prompt, answer, nodes)."""

    def __init__(self, db_path: str | Path) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS answer_node_marks (
                cache_key TEXT PRIMARY KEY,
                marks TEXT
            )
        """)

    @staticmethod
    def make_key(model_name: str, temperature: float, prompt: str, llm_answer: str, nodes_desc: str) -> str:
        payload = json.dumps(
            {
                "model": model_name,
                "temperature": temperature,
                "prompt": prompt,
                "llm_answer": llm_answer,
                "nodes_desc": nodes_desc,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> dict[str, bool] | None:
        row = self._conn.execute("SELECT marks FROM answer_node_marks WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, marks: dict[str, bool]) -> None:
        self._conn.execute("INSERT OR REPLACE INTO answer_node_marks VALUES (?, ?)", (key, json.dumps(marks)))

    def close(self) -> None:
        self._conn.close()


class QACache:
    """SQLite cache for QA predictions keyed on a hash of (model, temperature, prompt, question, graph).

    Uses autocommit + WAL mode for crash safety. Content-addressed so it works
    across datasets and splits without needing dataset-level metadata.
    """

    def __init__(self, db_path: str | Path) -> None:
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS qa_predictions (
                cache_key TEXT PRIMARY KEY,
                reasoning TEXT,
                answers TEXT,
                triples TEXT
            )
        """)

    @staticmethod
    def make_key(model_name: str, temperature: float, prompt: str, question: str, graph: str) -> str:
        payload = json.dumps(
            {"model": model_name, "temperature": temperature, "prompt": prompt, "question": question, "graph": graph},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> tuple[str | None, list[str], list[str]] | None:
        row = self._conn.execute(
            "SELECT reasoning, answers, triples FROM qa_predictions WHERE cache_key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        reasoning, answers_json, triples_json = row
        return reasoning, json.loads(answers_json), json.loads(triples_json)

    def put(
        self,
        key: str,
        reasoning: str | None,
        answers: list[str],
        triples: list[str],
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO qa_predictions VALUES (?, ?, ?, ?)",
            (key, reasoning, json.dumps(answers), json.dumps(triples)),
        )

    def close(self) -> None:
        self._conn.close()
