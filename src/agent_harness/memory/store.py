"""Async semantic memory store contract and in-memory implementation."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

_TOKEN_RE: re.Pattern[str] = re.compile(r"[a-z0-9]+")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "be",
        "do",
        "for",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "who",
        "you",
    }
)


def _validate_non_empty(value: str, field_name: str) -> str:
    """Validate that a string field is non-empty text.

    Args:
        value: Value to validate.
        field_name: Field name used in error messages.

    Returns:
        Stripped non-empty text.

    Raises:
        ValueError: If ``value`` is empty or whitespace-only.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _normalize_content(text: str) -> str:
    """Normalize memory content for case-insensitive deduplication.

    Args:
        text: Raw memory text.

    Returns:
        Lowercased, whitespace-collapsed string.
    """
    return " ".join(text.lower().split())


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric search tokens, excluding common stop words.

    Args:
        text: Query or memory text.

    Returns:
        Set of normalized search tokens.
    """
    tokens: set[str] = {
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in _STOP_WORDS
    }
    return tokens


@dataclass
class MemoryEntry:
    """One durable semantic fact or preference stored across sessions.

    Attributes:
        content: Concise statement of the fact or preference.
        namespace: Logical scope isolating memories (for example, a user ID).
        tags: Optional descriptive tags for retrieval or organization.
        memory_id: Unique identifier for this memory entry.
        created_at: UTC timestamp when the memory was first stored.
        updated_at: UTC timestamp when the memory was last updated.
    """

    content: str
    namespace: str = "default"
    tags: tuple[str, ...] = ()
    memory_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class MemoryStore(ABC):
    """Backend-agnostic async interface for cross-session semantic memory."""

    @abstractmethod
    async def add(self, entry: MemoryEntry) -> MemoryEntry:
        """Store a memory entry, deduplicating identical facts when appropriate.

        Args:
            entry: ``MemoryEntry`` to store.

        Returns:
            Stored ``MemoryEntry`` snapshot.
        """
        ...

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        namespace: str = "default",
        limit: int = 5,
    ) -> list[MemoryEntry]:
        """Retrieve relevant memories for a query within a namespace.

        Args:
            query: User prompt or search text.
            namespace: Namespace to search within.
            limit: Maximum number of memories to return.

        Returns:
            Ordered list of matching ``MemoryEntry`` snapshots.
        """
        ...

    @abstractmethod
    async def list_memories(
        self,
        *,
        namespace: str = "default",
    ) -> list[MemoryEntry]:
        """Return all memories in a namespace ordered newest first.

        Args:
            namespace: Namespace to list.

        Returns:
            List of ``MemoryEntry`` snapshots.
        """
        ...

    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """Delete a memory entry by ID if it exists.

        Args:
            memory_id: Identifier of the memory to remove.

        Returns:
            ``True`` if removed, else ``False``.
        """
        ...


class InMemoryMemoryStore(MemoryStore):
    """In-memory async ``MemoryStore`` with keyword scoring and deduplication."""

    def __init__(self) -> None:
        """Initialize an empty in-memory store."""
        self._entries: dict[str, MemoryEntry] = {}

    @staticmethod
    def _clone(entry: MemoryEntry) -> MemoryEntry:
        """Return a defensive copy of a ``MemoryEntry``.

        Args:
            entry: Source entry to copy.

        Returns:
            Copied ``MemoryEntry``.
        """
        return MemoryEntry(
            content=entry.content,
            namespace=entry.namespace,
            tags=tuple(entry.tags),
            memory_id=entry.memory_id,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
        )

    async def add(self, entry: MemoryEntry) -> MemoryEntry:
        """Add or update a memory entry, deduplicating by normalized content.

        Args:
            entry: ``MemoryEntry`` to store.

        Returns:
            Defensive copy of the stored ``MemoryEntry``.

        Raises:
            ValueError: If ``content``, ``namespace``, or ``memory_id`` is empty.
        """
        content: str = _validate_non_empty(entry.content, "content")
        namespace: str = _validate_non_empty(entry.namespace, "namespace")
        memory_id: str = _validate_non_empty(entry.memory_id, "memory_id")
        normalized: str = _normalize_content(content)

        existing: MemoryEntry
        for existing in self._entries.values():
            if (
                existing.namespace == namespace
                and _normalize_content(existing.content) == normalized
            ):
                merged_tags: tuple[str, ...] = tuple(
                    dict.fromkeys((*existing.tags, *entry.tags))
                )
                updated: MemoryEntry = MemoryEntry(
                    content=existing.content,
                    namespace=existing.namespace,
                    tags=merged_tags,
                    memory_id=existing.memory_id,
                    created_at=existing.created_at,
                    updated_at=datetime.now(UTC),
                )
                self._entries[existing.memory_id] = updated
                return self._clone(updated)

        stored: MemoryEntry = MemoryEntry(
            content=content,
            namespace=namespace,
            tags=tuple(dict.fromkeys(entry.tags)),
            memory_id=memory_id,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
        )
        self._entries[memory_id] = stored
        return self._clone(stored)

    async def search(
        self,
        query: str,
        *,
        namespace: str = "default",
        limit: int = 5,
    ) -> list[MemoryEntry]:
        """Search memories by token overlap, falling back to most recent entries.

        Args:
            query: Query text used to score memory relevance.
            namespace: Namespace to search within.
            limit: Maximum number of entries to return.

        Returns:
            Up to ``limit`` relevant ``MemoryEntry`` copies.

        Raises:
            ValueError: If ``namespace`` is empty or ``limit`` is not positive.
        """
        resolved_ns: str = _validate_non_empty(namespace, "namespace")
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        candidates: list[MemoryEntry] = [
            entry
            for entry in self._entries.values()
            if entry.namespace == resolved_ns
        ]
        if not candidates:
            return []

        query_tokens: set[str] = _tokenize(query)
        scored: list[tuple[int, datetime, MemoryEntry]] = []
        entry: MemoryEntry
        for entry in candidates:
            entry_tokens: set[str] = _tokenize(
                f"{entry.content} {' '.join(entry.tags)}"
            )
            overlap: int = len(query_tokens & entry_tokens)
            scored.append((overlap, entry.updated_at, entry))

        matched: list[tuple[int, datetime, MemoryEntry]] = [
            item for item in scored if item[0] > 0
        ]
        ranked: list[tuple[int, datetime, MemoryEntry]] = (
            matched if matched else scored
        )
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [self._clone(item[2]) for item in ranked[:limit]]

    async def list_memories(
        self,
        *,
        namespace: str = "default",
    ) -> list[MemoryEntry]:
        """List all memories in ``namespace`` ordered by ``updated_at`` descending.

        Args:
            namespace: Namespace to list.

        Returns:
            List of ``MemoryEntry`` copies.

        Raises:
            ValueError: If ``namespace`` is empty.
        """
        resolved_ns: str = _validate_non_empty(namespace, "namespace")
        ordered: list[MemoryEntry] = sorted(
            (
                entry
                for entry in self._entries.values()
                if entry.namespace == resolved_ns
            ),
            key=lambda item: item.updated_at,
            reverse=True,
        )
        return [self._clone(item) for item in ordered]

    async def delete(self, memory_id: str) -> bool:
        """Delete a memory entry by ID if present.

        Args:
            memory_id: Identifier of the memory to remove.

        Returns:
            ``True`` if removed, else ``False``.

        Raises:
            ValueError: If ``memory_id`` is empty.
        """
        validated_id: str = _validate_non_empty(memory_id, "memory_id")
        return self._entries.pop(validated_id, None) is not None
