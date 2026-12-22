"""SQLite session store for brain transcripts.

Storage is optional. Set ``FND_BRAIN_SESSION_DB`` (for example
``./data/brain-sessions.db``) to keep conversations and resume them later.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SessionStore:
    """Small SQLite store for messages. One file, no server."""

    def __init__(self, path: str) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        target = Path(self.path)
        if target.parent and str(target.parent) not in {"", "."}:
            target.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    extra TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )
            conn.commit()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with contextlib.closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            yield conn

    def ensure_session(self, session_id: str, title: str = "") -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, title[:120], now, now),
                )
                conn.commit()

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append one message. Extra data keeps tool calls and reasoning."""
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, extra, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content or "",
                    json.dumps(extra or {}, ensure_ascii=False, default=str),
                    now,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            conn.commit()

    def load(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Return the last ``limit`` messages in order."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, extra FROM messages WHERE session_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (session_id, max(1, int(limit))),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for role, content, extra in reversed(rows):
            message: dict[str, Any] = {"role": role, "content": content}
            try:
                parsed = json.loads(extra or "{}")
            except json.JSONDecodeError:
                parsed = {}
            if isinstance(parsed, dict):
                for key in ("tool_calls", "tool_call_id", "name", "reasoning"):
                    if key in parsed:
                        message[key] = parsed[key]
            messages.append(message)
        return messages

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions "
                "ORDER BY updated_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {"id": row[0], "title": row[1], "created_at": row[2], "updated_at": row[3]}
            for row in rows
        ]

    def delete(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()
