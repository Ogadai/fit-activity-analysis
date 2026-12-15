"""Local SQLite persistence for desktop Coach Chat threads and messages.

Stores desktop chat tables (``desktop_chat_sessions`` and ``desktop_chat_messages``)
inside the user's local ``cycling.db`` without modifying any existing tables.
"""

from __future__ import annotations

import json
import uuid
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from src import db


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def init_chat_tables() -> None:
    """Create desktop chat session & message tables if they do not exist."""
    db.init_db()
    with closing(db.get_connection()) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS desktop_chat_sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                last_interaction_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_desktop_chat_sessions_updated
                ON desktop_chat_sessions(updated_at DESC);

            CREATE TABLE IF NOT EXISTS desktop_chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES desktop_chat_sessions(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_desktop_chat_messages_session
                ON desktop_chat_messages(session_id, id ASC);
            """
        )
        conn.commit()


def create_session(title: str = "New Coaching Chat") -> dict[str, Any]:
    init_chat_tables()
    now = _utc_now()
    session_id = uuid.uuid4().hex[:12]
    clean_title = (title or "New Coaching Chat").strip()[:80]
    with closing(db.get_connection()) as conn:
        conn.execute(
            """
            INSERT INTO desktop_chat_sessions (id, title, last_interaction_id, created_at, updated_at)
            VALUES (?, ?, NULL, ?, ?)
            """,
            (session_id, clean_title, now, now),
        )
        conn.commit()
    return {
        "id": session_id,
        "title": clean_title,
        "last_interaction_id": None,
        "created_at": now,
        "updated_at": now,
    }


def list_sessions(limit: int = 40) -> list[dict[str, Any]]:
    init_chat_tables()
    with closing(db.get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.last_interaction_id, s.created_at, s.updated_at,
                   (SELECT COUNT(*) FROM desktop_chat_messages m WHERE m.session_id = s.id) AS message_count
            FROM desktop_chat_sessions s
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (max(1, min(int(limit), 100)),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_session(session_id: str) -> dict[str, Any] | None:
    init_chat_tables()
    with closing(db.get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM desktop_chat_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_session(
    session_id: str,
    *,
    title: str | None = None,
    last_interaction_id: str | None = ...,  # type: ignore[assignment]
) -> None:
    init_chat_tables()
    now = _utc_now()
    fields = ["updated_at = ?"]
    params: list[Any] = [now]
    if title is not None:
        fields.append("title = ?")
        params.append(title.strip()[:80] or "Coaching Chat")
    if last_interaction_id is not ...:
        fields.append("last_interaction_id = ?")
        params.append(last_interaction_id)
    params.append(session_id)
    with closing(db.get_connection()) as conn:
        conn.execute(
            f"UPDATE desktop_chat_sessions SET {', '.join(fields)} WHERE id = ?",
            params,
        )
        conn.commit()


def delete_session(session_id: str) -> bool:
    init_chat_tables()
    with closing(db.get_connection()) as conn:
        conn.execute("DELETE FROM desktop_chat_messages WHERE session_id = ?", (session_id,))
        cur = conn.execute("DELETE FROM desktop_chat_sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0


def add_message(
    session_id: str,
    role: str,
    content: str,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    init_chat_tables()
    now = _utc_now()
    tools_json = json.dumps(tool_calls) if tool_calls else None
    with closing(db.get_connection()) as conn:
        cur = conn.execute(
            """
            INSERT INTO desktop_chat_messages (session_id, role, content, tool_calls_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, tools_json, now),
        )
        conn.execute(
            "UPDATE desktop_chat_sessions SET updated_at = ? WHERE id = ?",
            (now, session_id),
        )
        conn.commit()
        msg_id = cur.lastrowid
    return {
        "id": msg_id,
        "session_id": session_id,
        "role": role,
        "content": content,
        "tool_calls": tool_calls or [],
        "created_at": now,
    }


def get_messages(session_id: str, limit: int = 200) -> list[dict[str, Any]]:
    init_chat_tables()
    with closing(db.get_connection()) as conn:
        rows = conn.execute(
            """
            SELECT id, session_id, role, content, tool_calls_json, created_at
            FROM desktop_chat_messages
            WHERE session_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (session_id, max(1, min(int(limit), 500))),
        ).fetchall()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        raw_tc = item.pop("tool_calls_json", None)
        if raw_tc:
            try:
                item["tool_calls"] = json.loads(raw_tc)
            except Exception:
                item["tool_calls"] = []
        else:
            item["tool_calls"] = []
        result.append(item)
    return result
