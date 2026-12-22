from __future__ import annotations

import gc
import sqlite3
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest

from fnd.audit import AuditStore
from fnd.brain.sessions import SessionStore
from fnd.factcheck_index import build_index, search


class _TrackingConnection(sqlite3.Connection):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.was_closed = False

    def close(self) -> None:
        self.was_closed = True
        super().close()


def _install_tracker(opened: list[_TrackingConnection]):
    real_connect = sqlite3.connect

    def _connect(*args, **kwargs):
        kwargs["factory"] = _TrackingConnection
        conn = real_connect(*args, **kwargs)
        opened.append(conn)
        return conn

    return _connect


def test_all_sqlite_stores_close_connections_and_commit():
    opened: list[_TrackingConnection] = []
    with (
        warnings.catch_warnings(),
        tempfile.TemporaryDirectory() as tmp,
        patch("sqlite3.connect", side_effect=_install_tracker(opened)),
    ):
        warnings.simplefilter("error", ResourceWarning)
        root = Path(tmp)

        audit_db = str(root / "audits.db")
        store = AuditStore(audit_db)
        store.save({"id": "rec-1", "created_at": "2026-01-01T00:00:00Z", "verdict": {}})
        assert store.get("rec-1")["id"] == "rec-1"
        assert [row["id"] for row in store.list(5)] == ["rec-1"]
        assert AuditStore(audit_db).get("rec-1")["id"] == "rec-1"

        session_db = str(root / "sessions.db")
        sessions = SessionStore(session_db)
        sessions.ensure_session("s1", "Demo")
        sessions.save_message("s1", "user", "hello")
        assert sessions.load("s1") == [{"role": "user", "content": "hello"}]
        assert [row["id"] for row in sessions.list_sessions()] == ["s1"]
        assert SessionStore(session_db).load("s1") == [{"role": "user", "content": "hello"}]
        sessions.delete("s1")
        assert sessions.list_sessions() == []

        fact_db = root / "factcheck.db"
        feed = [
            {
                "@type": "ClaimReview",
                "claimReviewed": "Free laptops are false",
                "reviewRating": {"alternateName": "False"},
                "author": {"name": "Example FactCheck"},
            }
        ]
        assert build_index(feed, fact_db) == 1
        assert search("free laptops", fact_db)
        gc.collect()

    assert len(opened) >= 12
    assert [conn for conn in opened if not conn.was_closed] == []


def test_sqlite_connections_close_on_error(tmp_path: Path):
    opened: list[_TrackingConnection] = []
    with patch("sqlite3.connect", side_effect=_install_tracker(opened)):
        store = AuditStore(str(tmp_path / "audits.db"))
        corrupt_db = tmp_path / "corrupt.db"
        corrupt_db.write_bytes(b"not a sqlite database")

        bad_store = AuditStore.__new__(AuditStore)
        bad_store.sqlite_path = str(corrupt_db)
        bad_store.max_memory_records = 10
        bad_store._memory = {}
        assert bad_store.get("missing") is None
        assert bad_store.list(5) == []

        assert search("free laptops", corrupt_db) == []

        sessions = SessionStore(str(tmp_path / "sessions.db"))
        with pytest.raises(RuntimeError, match="boom"), sessions._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                ("rolled-back", "x", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
            )
            raise RuntimeError("boom")
        assert sessions.list_sessions() == []

        # Keep existing valid store usable and verify all opened connections closed.
        store.save({"id": "ok", "created_at": "2026-01-01T00:00:00Z"})
        assert store.get("ok")["id"] == "ok"

    assert opened
    assert [conn for conn in opened if not conn.was_closed] == []
