"""Local SQLite index over the open ClaimReview feed.

The Data Commons fact-check feed
(``https://storage.googleapis.com/datacommons-feeds/factcheck/latest/data.json``)
is a free, keyless, CC BY 4.0 stream of schema.org ``ClaimReview`` items. It is
large (about 200 MB), so the app does not download it during a normal check.
Build a local index once with ``scripts/build_factcheck_db.py`` and set
``FND_FACTCHECK_INDEX=./data/factcheck.db``. Searches then run offline with
SQLite FTS5 and need no API key.

This module has no third-party dependency.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from .text_utils import normalize_whitespace, similarity

logger = logging.getLogger(__name__)

SOURCE = "Data Commons ClaimReview feed (CC BY 4.0)"
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’-]+")


def _clean(value) -> str:
    return normalize_whitespace(str(value or ""))


def _review_dict(item: dict) -> dict:
    rating = item.get("reviewRating") or {}
    if isinstance(rating, list):
        rating = rating[0] if rating else {}
    author = item.get("author") or {}
    if isinstance(author, list):
        author = author[0] if author else {}
    reviewed = item.get("itemReviewed") or {}
    if isinstance(reviewed, list):
        reviewed = reviewed[0] if reviewed else {}
    publisher = ""
    if isinstance(author, dict):
        publisher = _clean(author.get("name"))
    if not publisher and isinstance(reviewed, dict):
        claim_author = reviewed.get("author") or {}
        if isinstance(claim_author, list):
            claim_author = claim_author[0] if claim_author else {}
        if isinstance(claim_author, dict):
            publisher = _clean(claim_author.get("name"))
    rating_text = ""
    if isinstance(rating, dict):
        rating_text = _clean(
            rating.get("alternateName")
            or rating.get("ratingExplanation")
            or rating.get("name")
        )
    return {
        "text": _clean(item.get("claimReviewed") or reviewed.get("name")),
        "rating": rating_text[:160],
        "publisher": publisher[:160],
        "url": _clean(item.get("url")),
        "review_date": _clean(item.get("datePublished")),
        "language": _clean(item.get("inLanguage")),
    }


def iter_claim_reviews(feed) -> Iterator[dict]:
    """Yield normalised ClaimReview items from a parsed feed or item list."""
    if isinstance(feed, dict):
        elements = feed.get("dataFeedElement")
        if elements is None:
            elements = [feed]
    elif isinstance(feed, list):
        elements = feed
    else:
        return

    for element in elements or []:
        if not isinstance(element, dict):
            continue
        kind = str(element.get("@type", ""))
        if "ClaimReview" in kind:
            yield _review_dict(element)
            continue
        items = element.get("item", element)
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and "ClaimReview" in str(item.get("@type", "")):
                yield _review_dict(item)


def build_index(feed, db_path: str | Path) -> int:
    """Create or replace a search index from a parsed feed. Returns item count."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(target)) as connection, connection:
        connection.execute("DROP TABLE IF EXISTS claim_reviews_fts")
        connection.execute("DROP TABLE IF EXISTS claim_reviews")
        connection.execute(
            """
            CREATE TABLE claim_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                rating TEXT NOT NULL DEFAULT '',
                publisher TEXT NOT NULL DEFAULT '',
                url TEXT NOT NULL DEFAULT '',
                review_date TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT '',
                search_text TEXT NOT NULL DEFAULT ''
            )
            """
        )
        connection.execute(
            """
            CREATE VIRTUAL TABLE claim_reviews_fts USING fts5(
                search_text,
                content='claim_reviews',
                content_rowid='id'
            )
            """
        )
        rows = []
        for item in iter_claim_reviews(feed):
            if not item["text"]:
                continue
            search_text = " ".join(
                part
                for part in (
                    item["text"],
                    item["rating"],
                    item["publisher"],
                    item["language"],
                )
                if part
            )
            rows.append(
                (
                    item["text"],
                    item["rating"],
                    item["publisher"],
                    item["url"],
                    item["review_date"],
                    item["language"],
                    search_text,
                )
            )
        connection.executemany(
            "INSERT INTO claim_reviews "
            "(text, rating, publisher, url, review_date, language, search_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        connection.execute(
            "INSERT INTO claim_reviews_fts(rowid, search_text) "
            "SELECT id, search_text FROM claim_reviews"
        )
        count = len(rows)
    return count


def _tokens(text: str, limit: int = 8) -> list[str]:
    seen: list[str] = []
    for word in _WORD_RE.findall((text or "").lower()):
        if len(word) >= 3 and word not in seen:
            seen.append(word)
        if len(seen) >= limit:
            break
    return seen


def search(
    query: str,
    db_path: str | Path,
    *,
    limit: int = 5,
    min_overlap: float = 0.2,
) -> list[dict]:
    """Search the local index. Returns [] when the index is missing or empty."""
    cleaned = normalize_whitespace(query)
    path = Path(db_path) if db_path else None
    if not cleaned or path is None or not path.exists():
        return []
    tokens = _tokens(cleaned)
    if not tokens:
        return []
    try:
        with contextlib.closing(sqlite3.connect(path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            try:
                match = " OR ".join('"' + token.replace('"', "") + '"' for token in tokens)
                rows = connection.execute(
                    """
                    SELECT c.* FROM claim_reviews_fts f
                    JOIN claim_reviews c ON c.id = f.rowid
                    WHERE claim_reviews_fts MATCH ?
                    ORDER BY bm25(claim_reviews_fts)
                    LIMIT ?
                    """,
                    (match, max(limit * 3, 10)),
                ).fetchall()
            except sqlite3.Error:
                where = " OR ".join("search_text LIKE ?" for _ in tokens)
                rows = connection.execute(
                    f"SELECT * FROM claim_reviews WHERE {where} LIMIT ?",  # noqa: S608 - fixed clause
                    [f"%{token}%" for token in tokens] + [max(limit * 3, 10)],
                ).fetchall()
    except sqlite3.Error as exc:
        logger.info("Fact-check index search failed: %s", exc)
        return []

    results: list[dict] = []
    for row in rows:
        overlap = similarity(cleaned, row["text"])
        word_overlap = len(set(tokens) & set(_tokens(row["text"], limit=40))) / max(
            1, len(tokens)
        )
        score = max(overlap, word_overlap)
        if score < min_overlap:
            continue
        results.append(
            {
                "text": row["text"],
                "rating": row["rating"],
                "publisher": row["publisher"],
                "review_url": row["url"],
                "review_date": row["review_date"],
                "language": row["language"],
                "score": round(score, 3),
                "source": SOURCE,
            }
        )
        if len(results) >= limit:
            break
    return results


def parse_feed_text(raw: str):
    """Parse feed JSON text or JSON Lines (one ClaimReview per line)."""
    text = (raw or "").strip()
    if not text:
        return {"dataFeedElement": []}
    if text.startswith("{") or text.startswith("["):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items
