"""
db.py — SQLite persistence layer.

Keeps documents metadata + full chat history on disk, so the dashboard and
history tab survive an app restart (not just an in-memory session).
"""

import sqlite3
import json
import os
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "docmind.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            chunks INTEGER NOT NULL,
            uploaded_at REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            latency_ms INTEGER,
            timestamp REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()


# ---- documents ----
def add_document(name: str, chunks: int):
    conn = get_conn()
    conn.execute(
        "INSERT INTO documents (name, chunks, uploaded_at) VALUES (?, ?, ?)",
        (name, chunks, time.time()),
    )
    conn.commit()
    conn.close()


def get_documents():
    conn = get_conn()
    rows = conn.execute("SELECT name, chunks FROM documents ORDER BY id").fetchall()
    conn.close()
    return [{"name": r["name"], "chunks": r["chunks"]} for r in rows]


# ---- messages ----
def add_message(session_id: str, role: str, content: str, sources=None, latency_ms=None):
    conn = get_conn()
    conn.execute(
        "INSERT INTO messages (session_id, role, content, sources, latency_ms, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(sources or []), latency_ms, time.time()),
    )
    conn.commit()
    conn.close()


def get_messages(session_id: str):
    conn = get_conn()
    rows = conn.execute(
        "SELECT role, content, sources, latency_ms, timestamp FROM messages "
        "WHERE session_id = ? ORDER BY id", (session_id,)
    ).fetchall()
    conn.close()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources"]) if r["sources"] else [],
            "latency_ms": r["latency_ms"],
            "timestamp": r["timestamp"],
        }
        for r in rows
    ]


def get_question_history(session_id: str):
    return [m for m in get_messages(session_id) if m["role"] == "user"]


# ---- stats ----
def get_stats(session_id: str):
    docs = get_documents()
    conn = get_conn()
    q_count = conn.execute(
        "SELECT COUNT(*) c FROM messages WHERE session_id = ? AND role = 'user'", (session_id,)
    ).fetchone()["c"]
    conn.close()
    return {
        "num_documents": len(docs),
        "num_chunks": sum(d["chunks"] for d in docs),
        "questions_asked": q_count,
        "documents": docs,
    }


# ---- reset ----
def reset_all():
    conn = get_conn()
    conn.execute("DELETE FROM documents")
    conn.execute("DELETE FROM messages")
    conn.commit()
    conn.close()


init_db()
