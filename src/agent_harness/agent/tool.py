from abc import ABC, abstractmethod
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]


class Tool(ABC):
    @property
    @abstractmethod
    def definition(self) -> ToolDefinition: ...

    @abstractmethod
    def execute(self, **kwargs: Any) -> str | Awaitable[str]:
        """Execute work or return a coroutine for asynchronous work.

        Synchronous implementations run outside the event-loop thread.
        Returned coroutines are awaited on the agent's event loop.
        Blocking I/O should have a finite timeout because an executing thread
        cannot be forcibly cancelled.

        Args:
            **kwargs: Arguments supplied by the model for this tool call.

        Returns:
            Tool output or an awaitable producing output for the conversation.
        """
        ...
