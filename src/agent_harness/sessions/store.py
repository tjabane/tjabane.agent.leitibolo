"""Async session store contract and in-memory implementation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agent_harness.core.context import Event


def _validate_session_id(session_id: str) -> str:
    """Validate that a session identifier is non-empty text.

    Args:
        session_id: Proposed session identifier.

    Returns:
        The validated session identifier.

    Raises:
        ValueError: If ``session_id`` is empty or whitespace-only.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string.")
    return session_id


@dataclass
class Session:
    """Persisted conversation state spanning multiple agent runs.

    Attributes:
        session_id: Unique identifier for the conversation session.
        events: Ordered event history accumulated across runs.
        created_at: UTC timestamp when the session was first created.
        updated_at: UTC timestamp when the session was last saved.
    """

    session_id: str
    events: list[Event] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class SessionStore(ABC):
    """Backend-agnostic async interface for storing and retrieving sessions."""

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session by ID, or ``None`` if it does not exist.

        Args:
            session_id: Identifier of the session to look up.

        Returns:
            The matching ``Session``, or ``None`` when absent.
        """
        ...

    @abstractmethod
    async def get_or_create(self, session_id: str) -> Session:
        """Return an existing session or create and store a new one.

        Args:
            session_id: Identifier of the session to retrieve or create.

        Returns:
            Existing or newly created ``Session``.
        """
        ...

    @abstractmethod
    async def save(self, session: Session) -> None:
        """Persist updated session state.

        Args:
            session: Session object to store or overwrite.
        """
        ...

    @abstractmethod
    async def delete(self, session_id: str) -> bool:
        """Delete a session if it exists.

        Args:
            session_id: Identifier of the session to remove.

        Returns:
            ``True`` if the session existed and was deleted, else ``False``.
        """
        ...

    @abstractmethod
    async def list_sessions(self) -> list[Session]:
        """Return all stored sessions sorted from most recently updated to oldest.

        Returns:
            List of stored ``Session`` snapshots.
        """
        ...


class InMemorySessionStore(SessionStore):
    """In-memory async ``SessionStore`` backed by a dictionary."""

    def __init__(self) -> None:
        """Initialize an empty in-memory session store."""
        self._sessions: dict[str, Session] = {}

    @staticmethod
    def _clone(session: Session) -> Session:
        """Return a defensive copy so caller mutations do not bypass ``save()``.

        Args:
            session: Source session to copy.

        Returns:
            New ``Session`` instance with a shallow copy of ``events``.
        """
        return Session(
            session_id=session.session_id,
            events=list(session.events),
            created_at=session.created_at,
            updated_at=session.updated_at,
        )

    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session copy by ID, or ``None`` if absent.

        Args:
            session_id: Identifier of the session to look up.

        Returns:
            Defensive copy of the ``Session``, or ``None``.

        Raises:
            ValueError: If ``session_id`` is empty.
        """
        validated: str = _validate_session_id(session_id)
        existing: Session | None = self._sessions.get(validated)
        return self._clone(existing) if existing is not None else None

    async def get_or_create(self, session_id: str) -> Session:
        """Return an existing session or create and store an empty one.

        Args:
            session_id: Identifier of the session to retrieve or create.

        Returns:
            Defensive copy of the existing or newly created ``Session``.

        Raises:
            ValueError: If ``session_id`` is empty.
        """
        validated: str = _validate_session_id(session_id)
        existing: Session | None = self._sessions.get(validated)
        if existing is not None:
            return self._clone(existing)
        now: datetime = datetime.now(UTC)
        created: Session = Session(
            session_id=validated,
            events=[],
            created_at=now,
            updated_at=now,
        )
        self._sessions[validated] = created
        return self._clone(created)

    async def save(self, session: Session) -> None:
        """Store a defensive copy of ``session`` keyed by ``session.session_id``.

        Args:
            session: Session to persist in memory.

        Raises:
            ValueError: If ``session.session_id`` is empty.
        """
        validated: str = _validate_session_id(session.session_id)
        self._sessions[validated] = self._clone(session)

    async def delete(self, session_id: str) -> bool:
        """Remove a session from memory if present.

        Args:
            session_id: Identifier of the session to delete.

        Returns:
            ``True`` if removed, else ``False``.

        Raises:
            ValueError: If ``session_id`` is empty.
        """
        validated: str = _validate_session_id(session_id)
        return self._sessions.pop(validated, None) is not None

    async def list_sessions(self) -> list[Session]:
        """Return defensive copies of all sessions ordered by ``updated_at`` desc.

        Returns:
            List of ``Session`` copies sorted newest first.
        """
        ordered: list[Session] = sorted(
            self._sessions.values(),
            key=lambda item: item.updated_at,
            reverse=True,
        )
        return [self._clone(item) for item in ordered]
