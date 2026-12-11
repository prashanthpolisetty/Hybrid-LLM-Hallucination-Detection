"""
src/storage.py
──────────────
Initializes and manages the SQLite runtime database.
Tables: queries, claims, evidence, run_logs
"""
from __future__ import annotations
import sqlite3
import json
from pathlib import Path
from urllib.parse import urlparse
from src.config_loader import cfg

DB_PATH = Path(cfg["storage"]["db_path"])
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they don't exist."""
    with get_connection() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS queries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            question    TEXT NOT NULL,
            llm_model   TEXT,
            raw_answer  TEXT,
            overall_risk TEXT,
            corrected_answer TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS claims (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id        INTEGER REFERENCES queries(id),
            claim_index     INTEGER,
            claim_text      TEXT,
            risk_score      REAL,
            risk_label      TEXT,   -- 'LOW' or 'HIGH'
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS evidence (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            claim_id        INTEGER REFERENCES claims(id),
            source_url      TEXT,
            source_domain   TEXT,
            passage_text    TEXT,
            similarity_score REAL,
            entailment_prob  REAL,
            contradiction_prob REAL,
            neutral_prob    REAL,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS run_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            query_id    INTEGER REFERENCES queries(id),
            stage       TEXT,
            status      TEXT,
            details     TEXT,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)


def save_query(
    question: str,
    raw_answer: str,
    llm_model: str = "gemini-1.5-flash",
    overall_risk: str = "LOW",
    corrected_answer: str | None = None,
) -> int:
    """Saves a query record and returns its id."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO queries (question, llm_model, raw_answer, overall_risk, corrected_answer)
               VALUES (?, ?, ?, ?, ?)""",
            (question, llm_model, raw_answer, overall_risk, corrected_answer),
        )
        return cur.lastrowid


def save_claim(
    query_id: int,
    claim_index: int,
    claim_text: str,
    risk_score: float,
    risk_label: str,
) -> int:
    """Saves an atomic claim record and returns its id."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO claims (query_id, claim_index, claim_text, risk_score, risk_label)
               VALUES (?, ?, ?, ?, ?)""",
            (query_id, claim_index, claim_text, risk_score, risk_label),
        )
        return cur.lastrowid


def save_evidence(
    claim_id: int,
    source_url: str,
    passage_text: str,
    similarity_score: float = 0.0,
    entailment_prob: float = 0.0,
    contradiction_prob: float = 0.0,
    neutral_prob: float = 0.0,
):
    """Saves an evidence item linked to a claim."""
    domain = urlparse(source_url).netloc if source_url else ""
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO evidence (
                claim_id, source_url, source_domain, passage_text,
                similarity_score, entailment_prob, contradiction_prob, neutral_prob
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                claim_id,
                source_url,
                domain,
                passage_text,
                similarity_score,
                entailment_prob,
                contradiction_prob,
                neutral_prob,
            ),
        )


def log_stage(query_id: int | None, stage: str, status: str, details: dict = None):
    """Log a pipeline stage execution event."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO run_logs (query_id, stage, status, details) VALUES (?, ?, ?, ?)",
            (query_id, stage, status, json.dumps(details or {})),
        )


def get_recent_history(limit: int = 15) -> list[dict]:
    """Retrieves recent queries and their status for UI or audit purposes."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, question, overall_risk, created_at,
                      (SELECT COUNT(*) FROM claims WHERE query_id = queries.id) as claim_count
               FROM queries
               ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at: {DB_PATH}")
