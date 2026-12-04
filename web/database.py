"""
AURA — SQLite storage for parents, children, screening sessions and results.
Database file: web/aura.db (override with AURA_DB_PATH).
"""
import json
import os
import sqlite3
from contextlib import closing
from datetime import date

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = os.environ.get("AURA_DB_PATH", os.path.join(os.path.dirname(__file__), "aura.db"))

RESULT_FIELDS = ("model1_prob", "model1_gb", "model1_tabt", "model2_prob", "model2_severity",
                 "model3_prob", "model3_seqs", "final_prob", "risk_level", "q_answers")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    email      TEXT UNIQUE NOT NULL,
    password   TEXT NOT NULL,
    first_name TEXT NOT NULL,
    last_name  TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS children (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL REFERENCES users(id),
    name           TEXT NOT NULL,
    dob            TEXT NOT NULL,
    gender         TEXT NOT NULL,
    jaundice       TEXT DEFAULT 'no',
    family_history TEXT DEFAULT 'no',
    created_at     TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS sessions (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id INTEGER NOT NULL REFERENCES children(id),
    user_id  INTEGER NOT NULL REFERENCES users(id),
    date     TEXT DEFAULT (datetime('now')),
    status   TEXT DEFAULT 'in_progress'
);
CREATE TABLE IF NOT EXISTS results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL UNIQUE REFERENCES sessions(id),
    model1_prob     REAL,
    model1_gb       REAL,
    model1_tabt     REAL,
    model2_prob     REAL,
    model2_severity TEXT,
    model3_prob     REAL,
    model3_seqs     INTEGER,
    final_prob      REAL,
    risk_level      TEXT,
    q_answers       TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);
-- also enforces one result row per session on databases created by older versions
CREATE UNIQUE INDEX IF NOT EXISTS idx_results_session ON results(session_id);
"""


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with closing(get_conn()) as conn, conn:
        conn.executescript(SCHEMA)


def calc_age(dob_str: str) -> int:
    """Age in completed years."""
    dob, today = date.fromisoformat(dob_str), date.today()
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def _child_dict(row):
    c = dict(row)
    c["age"] = calc_age(c["dob"])
    c["q_type"] = "qchat" if c["age"] < 4 else "aq10"
    return c


# ── Users ────────────────────────────────────────────────────
def register_user(email, password, first_name, last_name):
    """Returns the new user id, or None if the email is already registered."""
    try:
        with closing(get_conn()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO users (email, password, first_name, last_name) VALUES (?,?,?,?)",
                (email.lower().strip(), generate_password_hash(password),
                 first_name.strip(), last_name.strip()))
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def login_user(email, password):
    with closing(get_conn()) as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?",
                            (email.lower().strip(),)).fetchone()
    if user and check_password_hash(user["password"], password):
        return dict(user)
    return None


def get_user(user_id):
    with closing(get_conn()) as conn:
        user = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(user) if user else None


# ── Children ─────────────────────────────────────────────────
def add_child(user_id, name, dob, gender, jaundice="no", family_history="no"):
    with closing(get_conn()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO children (user_id, name, dob, gender, jaundice, family_history) "
            "VALUES (?,?,?,?,?,?)",
            (user_id, name.strip(), dob, gender.lower(), jaundice.lower(), family_history.lower()))
        return cur.lastrowid


def get_children(user_id):
    with closing(get_conn()) as conn:
        rows = conn.execute("SELECT * FROM children WHERE user_id = ? ORDER BY created_at DESC",
                            (user_id,)).fetchall()
    return [_child_dict(r) for r in rows]


def get_child(child_id):
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return _child_dict(row) if row else None


# ── Sessions ─────────────────────────────────────────────────
def create_session(child_id, user_id):
    with closing(get_conn()) as conn, conn:
        return conn.execute("INSERT INTO sessions (child_id, user_id) VALUES (?,?)",
                            (child_id, user_id)).lastrowid


def get_sessions(user_id, limit=10):
    with closing(get_conn()) as conn:
        rows = conn.execute("""
            SELECT s.*, c.name AS child_name, r.final_prob, r.risk_level
            FROM sessions s
            JOIN children c ON s.child_id = c.id
            LEFT JOIN results r ON r.session_id = s.id
            WHERE s.user_id = ?
            ORDER BY s.date DESC
            LIMIT ?""", (user_id, limit)).fetchall()
    return [dict(r) for r in rows]


# ── Results ──────────────────────────────────────────────────
def save_result(session_id, **fields):
    """Insert or update the result row of a session. Only the fields passed
    are written, so saving one model's output keeps the others."""
    unknown = set(fields) - set(RESULT_FIELDS)
    if unknown:
        raise ValueError(f"Unknown result fields: {unknown}")
    if fields.get("q_answers") is not None:
        fields["q_answers"] = json.dumps(fields["q_answers"])
    cols = list(fields)
    with closing(get_conn()) as conn, conn:
        conn.execute("INSERT OR IGNORE INTO results (session_id) VALUES (?)", (session_id,))
        if cols:
            conn.execute(f"UPDATE results SET {', '.join(c + ' = ?' for c in cols)} "
                         "WHERE session_id = ?", [fields[c] for c in cols] + [session_id])
        if fields.get("final_prob") is not None:
            conn.execute("UPDATE sessions SET status = 'completed' WHERE id = ?", (session_id,))


def get_result(session_id):
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM results WHERE session_id = ?", (session_id,)).fetchone()
    return dict(row) if row else None


def get_all_results(user_id):
    with closing(get_conn()) as conn:
        rows = conn.execute("""
            SELECT r.*, s.date, c.name AS child_name
            FROM results r
            JOIN sessions s ON r.session_id = s.id
            JOIN children c ON s.child_id = c.id
            WHERE s.user_id = ?
            ORDER BY s.date DESC""", (user_id,)).fetchall()
    return [dict(r) for r in rows]
