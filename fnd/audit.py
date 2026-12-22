"""Immutable audit bundles for newsroom and legal review.

An audit bundle stores the input hash, retrieved evidence, per-stage trail,
verdict, provenance report and optional media report. The record hash makes
tampering visible. If ``FND_AUDIT_SECRET`` is set, an HMAC-SHA256 signature
binds the hash to the secret. Bundles can be stored in SQLite and exported as
JSON files.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import sqlite3
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = "fnd.audit.v1"
MAX_MEMORY_RECORDS = 1000


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def record_hash(record: dict) -> str:
    body = {key: value for key, value in record.items() if key not in {"record_hash", "signature"}}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def sign_record(record: dict, secret: str) -> str:
    digest = record.get("record_hash") or record_hash(record)
    return "hmac-sha256:" + hmac.new(
        secret.encode("utf-8"), digest.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def verify_audit(record: dict, secret: str = "") -> bool:
    """Check the record hash and, when a secret is given, the signature."""
    if not isinstance(record, dict):
        return False
    expected = record_hash(record)
    if not hmac.compare_digest(str(record.get("record_hash", "")), expected):
        return False
    if secret:
        signature = str(record.get("signature", ""))
        if not hmac.compare_digest(signature, sign_record(record, secret)):
            return False
    return True


def input_summary(*, text: str = "", url: str = "", filename: str = "") -> dict:
    clean_text = text or ""
    return {
        "kind": "file" if filename else ("url" if url else "text"),
        "url": url,
        "filename": filename,
        "chars": len(clean_text),
        "text_sha256": hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
        if clean_text
        else "",
    }


def build_audit_record(
    *,
    verdict,
    input_info: dict | None = None,
    provenance: dict | None = None,
    media: dict | None = None,
    decision: dict | None = None,
    claims: list | None = None,
    settings=None,
    created_at: str | None = None,
) -> dict:
    """Create an audit record with a hash and optional HMAC signature."""
    if hasattr(verdict, "to_dict"):
        verdict = verdict.to_dict()
    if not isinstance(verdict, dict):
        verdict = {"label": "Unknown", "confidence": 0.0}

    from . import __version__  # noqa: PLC0415 - avoid import cycle

    record: dict = {
        "schema": SCHEMA,
        "id": uuid.uuid4().hex,
        "created_at": created_at or _utc_now(),
        "app_version": __version__,
        "input": input_info or {},
        "verdict": {
            "label": verdict.get("label"),
            "confidence": verdict.get("confidence"),
            "reason": verdict.get("reason"),
            "method": verdict.get("method"),
            "evidence": verdict.get("evidence", []),
            "trail": verdict.get("trail", []),
            "truncated": verdict.get("truncated", False),
            "ai_generated": verdict.get("ai_generated"),
            "content_type": verdict.get("content_type"),
            "clickbait": verdict.get("clickbait"),
        },
        "provenance": provenance or {},
        "media": media,
        "decision": decision or {},
        "claims": claims or [],
    }
    record["record_hash"] = record_hash(record)
    secret = getattr(settings, "audit_secret", "") if settings else ""
    if secret:
        record["signature"] = sign_record(record, secret)
    return record


class AuditStore:
    """Store audit bundles in SQLite when a path is set, else in memory.

    The in-memory store keeps only the newest ``max_memory_records`` bundles,
    so a long-running server does not grow without limit.
    """

    def __init__(self, sqlite_path: str = "", max_memory_records: int = MAX_MEMORY_RECORDS) -> None:
        self.sqlite_path = (sqlite_path or "").strip()
        self.max_memory_records = max(1, max_memory_records)
        self._memory: OrderedDict[str, dict] = OrderedDict()
        if not self.sqlite_path:
            logger.info(
                "Audit bundles are kept in memory (newest %d only); set FND_AUDIT_SQLITE_PATH "
                "or FND_DATABASE_URL to keep them",
                self.max_memory_records,
            )
        if self.sqlite_path:
            path = Path(self.sqlite_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.closing(sqlite3.connect(self.sqlite_path)) as connection, connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audits (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        record_hash TEXT NOT NULL,
                        signature TEXT NOT NULL DEFAULT '',
                        record_json TEXT NOT NULL
                    )
                    """
                )

    @property
    def persistent(self) -> bool:
        return bool(self.sqlite_path)

    def save(self, record: dict) -> None:
        record_id = str(record.get("id", ""))
        if not record_id:
            raise ValueError("audit record has no id")
        if not self.sqlite_path:
            self._memory.pop(record_id, None)
            self._memory[record_id] = record
            while len(self._memory) > self.max_memory_records:
                self._memory.popitem(last=False)
            return
        with contextlib.closing(sqlite3.connect(self.sqlite_path)) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO audits (id, created_at, record_hash, signature, record_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record_id,
                    str(record.get("created_at", "")),
                    str(record.get("record_hash", "")),
                    str(record.get("signature", "")),
                    canonical_json(record),
                ),
            )

    def get(self, record_id: str) -> dict | None:
        if not self.sqlite_path:
            return self._memory.get(record_id)
        try:
            with contextlib.closing(sqlite3.connect(self.sqlite_path)) as connection, connection:
                row = connection.execute(
                    "SELECT record_json FROM audits WHERE id = ?", (record_id,)
                ).fetchone()
        except sqlite3.Error as exc:
            logger.warning("Audit lookup failed: %s", exc)
            return None
        if not row:
            return None
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return None

    def list(self, limit: int = 20) -> list[dict]:
        if limit <= 0:
            return []
        if not self.sqlite_path:
            return sorted(
                self._memory.values(),
                key=lambda record: str(record.get("created_at", "")),
                reverse=True,
            )[:limit]
        try:
            with contextlib.closing(sqlite3.connect(self.sqlite_path)) as connection, connection:
                rows = connection.execute(
                    "SELECT record_json FROM audits ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        except sqlite3.Error:
            return []
        records = []
        for row in rows:
            try:
                records.append(json.loads(row[0]))
            except json.JSONDecodeError:
                continue
        return records


def render_markdown(record: dict, *, valid: bool | None = None) -> str:
    """Render an audit bundle as a short newsroom-ready Markdown report."""
    verdict = record.get("verdict") or {}
    provenance = record.get("provenance") or {}
    lines = [
        "# Verification report",
        "",
        f"- Audit ID: `{record.get('id', '')}`",
        f"- Created: {record.get('created_at', '')}",
        f"- App version: {record.get('app_version', '')}",
    ]
    if valid is not None:
        lines.append(f"- Signature check: {'valid' if valid else 'INVALID'}")
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- Label: **{verdict.get('label', '')}**",
            f"- Confidence: {verdict.get('confidence', '')}%",
            f"- Method: {verdict.get('method', '')}",
            f"- Reason: {verdict.get('reason', '')}",
        ]
    )
    ai = verdict.get("ai_generated")
    if isinstance(ai, dict):
        lines.append(
            f"- AI-text check: {ai.get('label', '')} "
            f"({ai.get('ai_probability', '')}% likelihood, separate from Real/Fake)"
        )
    clickbait = verdict.get("clickbait")
    if isinstance(clickbait, dict):
        lines.append(
            f"- Clickbait signal: {clickbait.get('label', '')} "
            f"(score {clickbait.get('score', '')})"
        )
    claims = record.get("claims") or []
    if claims:
        lines.extend(["", "## Claims checked", ""])
        for claim in claims:
            lines.append(f"- {claim.get('text', '')}")
    evidence = verdict.get("evidence") or []
    if evidence:
        lines.extend(["", "## Evidence", ""])
        for item in evidence:
            lines.append(
                f"- [{item.get('stance', '')}] {item.get('source', '')}: "
                f"{item.get('title', '')} {item.get('url', '')}"
            )
    facts = (provenance.get("fact_checks") or {}).get("results") or []
    if facts:
        lines.extend(["", "## Fact-check matches", ""])
        for item in facts:
            lines.append(
                f"- {item.get('rating', '') or 'no rating'} | "
                f"{item.get('publisher', '')} | {item.get('review_url', '')}"
            )
    domain = provenance.get("domain") or {}
    if domain.get("host"):
        reputation = domain.get("reputation") or {}
        lines.extend(
            [
                "",
                "## Source domain",
                "",
                f"- Host: {domain.get('host', '')}",
            ]
        )
        if reputation.get("known"):
            lines.append(
                f"- Reputation: {reputation.get('category', '')} "
                f"(score {reputation.get('score', '')}, CRED-1)"
            )
        elif reputation.get("checked"):
            lines.append("- Reputation: not in the CRED-1 list (unknown, not proven reliable)")
    trail = verdict.get("trail") or []
    if trail:
        lines.extend(["", "## Stage trail", ""])
        for step in trail:
            lines.append(
                f"- {step.get('stage', '')} [{step.get('status', '')}]: "
                f"{step.get('detail', '')}"
            )
    lines.extend(
        [
            "",
            "---",
            "",
            f"Record hash: `{record.get('record_hash', '')}`",
            f"Signature: `{record.get('signature', '') or '(none)'}`",
            "",
            "Treat this report as a hint for a human reviewer, not a final truth verdict.",
            "",
        ]
    )
    return "\n".join(lines)


def export_audit_file(record: dict, directory: str) -> str:
    """Write one audit bundle to ``directory/<id>.json`` and return the path."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch for ch in str(record.get("id", "audit")) if ch.isalnum() or ch in "-_")
    path = target_dir / f"{safe_id or 'audit'}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


class PostgresAuditStore:
    """PostgreSQL audit store for shared newsroom deployments.

    Needs the optional ``psycopg`` package and ``FND_DATABASE_URL``, for
    example ``postgresql://user:pass@host:5432/fnd``.
    """

    def __init__(self, url: str) -> None:
        import psycopg  # noqa: PLC0415 - optional dependency

        self.url = url
        with psycopg.connect(self.url) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    record_hash TEXT NOT NULL,
                    signature TEXT NOT NULL DEFAULT '',
                    record_json JSONB NOT NULL
                )
                """
            )

    @property
    def persistent(self) -> bool:
        return True

    def save(self, record: dict) -> None:
        import psycopg  # noqa: PLC0415

        record_id = str(record.get("id", ""))
        if not record_id:
            raise ValueError("audit record has no id")
        with psycopg.connect(self.url) as connection:
            connection.execute(
                """
                INSERT INTO audits (id, created_at, record_hash, signature, record_json)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    created_at = EXCLUDED.created_at,
                    record_hash = EXCLUDED.record_hash,
                    signature = EXCLUDED.signature,
                    record_json = EXCLUDED.record_json
                """,
                (
                    record_id,
                    str(record.get("created_at", "")),
                    str(record.get("record_hash", "")),
                    str(record.get("signature", "")),
                    canonical_json(record),
                ),
            )

    def get(self, record_id: str) -> dict | None:
        import psycopg  # noqa: PLC0415

        try:
            with psycopg.connect(self.url) as connection:
                row = connection.execute(
                    "SELECT record_json FROM audits WHERE id = %s", (record_id,)
                ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.warning("PostgreSQL audit lookup failed: %s", exc)
            return None
        if not row:
            return None
        value = row[0]
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return None
        return value if isinstance(value, dict) else None

    def list(self, limit: int = 20) -> list[dict]:
        import psycopg  # noqa: PLC0415

        try:
            with psycopg.connect(self.url) as connection:
                rows = connection.execute(
                    "SELECT record_json FROM audits ORDER BY created_at DESC LIMIT %s",
                    (max(0, limit),),
                ).fetchall()
        except Exception:  # noqa: BLE001
            return []
        records = []
        for row in rows:
            value = row[0]
            if isinstance(value, str):
                try:
                    records.append(json.loads(value))
                except json.JSONDecodeError:
                    continue
            elif isinstance(value, dict):
                records.append(value)
        return records


def build_audit_store(settings) -> AuditStore | PostgresAuditStore:
    """Use PostgreSQL when configured and available, else SQLite or memory."""
    url = getattr(settings, "database_url", "")
    if url:
        try:
            return PostgresAuditStore(url)
        except Exception as exc:  # noqa: BLE001 - keep the app running
            logger.warning("PostgreSQL unavailable (%s); using SQLite or memory", exc)
    return AuditStore(getattr(settings, "audit_sqlite_path", ""))
