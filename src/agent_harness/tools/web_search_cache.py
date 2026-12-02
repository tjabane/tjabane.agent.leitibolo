"""Persistent storage for successful web-search responses."""

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from time import time
from typing import Any


class WebSearchCache:
    """Cache web-search responses across processes using SQLite."""

    def __init__(self, path: str | Path, ttl_seconds: float = 86400) -> None:
        """Create the database if it does not exist.

        Args:
            path: Location of the cache database.
            ttl_seconds: Lifetime of a response, in seconds.

        Raises:
            ValueError: If the lifetime is not finite and positive.
        """
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Cache lifetime must be finite and positive.")
        self.path: Path = Path(path)
        self.ttl_seconds: float = ttl_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection: sqlite3.Connection
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS searches (
                    cache_key TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            connection.commit()

    def make_key(self, request: dict[str, Any]) -> str:
        """Build a stable key from a provider and its search parameters.

        Args:
            request: JSON-serializable parameters, excluding credentials.

        Returns:
            A SHA-256 hash independent of dictionary insertion order.
        """
        serialized: str = json.dumps(request, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        """Look up a response that has not expired.

        Args:
            key: Hash identifying the search request.

        Returns:
            The saved response, or None if absent or expired.
        """
        connection: sqlite3.Connection
        row: tuple[str] | None
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                """
                SELECT response FROM searches
                WHERE cache_key = ? AND expires_at > ?
                """,
                (key, time()),
            ).fetchone()
        return row[0] if row is not None else None

    def put(self, key: str, response: str) -> None:
        """Save a successful response with an expiration timestamp.

        Args:
            key: Hash identifying the search request.
            response: Validated tool response to reuse on subsequent requests.
        """
        connection: sqlite3.Connection
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO searches (cache_key, response, expires_at)
                VALUES (?, ?, ?)
                """,
                (key, response, time() + self.ttl_seconds),
            )
            connection.commit()
