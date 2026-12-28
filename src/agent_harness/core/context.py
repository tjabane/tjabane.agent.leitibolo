"""The context and its ordered event history."""

from collections.abc import Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from .messages import Message


@dataclass(frozen=True)
class Event:
    run_id: str
    message: Message
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    parent_call_id: str | None = None
    event_id: str = field(default_factory=lambda: str(uuid4()))


class Context:
    """Ordered event history for a single run, optionally seeded from a session."""

    def __init__(self, *, events: Iterable[Event] = ()) -> None:
        """Initialize a run context with a fresh run ID and optional prior events.

        Args:
            events: Optional prior events loaded from a session.
        """
        self._run_id: str = str(uuid4())
        self._events: list[Event] = list(events)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def events(self) -> tuple[Event, ...]:
        """Return a read-only snapshot of the event history."""
        return tuple(self._events)

    def add_event(
        self, message: Message, *, parent_call_id: str | None = None
    ) -> Event:
        """Record a message with this context's run ID."""
        event: Event = Event(
            run_id=self.run_id, message=message, parent_call_id=parent_call_id
        )
        self._events.append(event)
        return event

    def add_events(self, messages: Iterable[Message]) -> None:
        message: Message
        for message in messages:
            self.add_event(message=message)


ACTIVE_CALL: ContextVar[tuple[Context, str] | None] = ContextVar(
    "active_call", default=None
)
