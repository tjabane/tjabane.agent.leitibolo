from abc import ABC, abstractmethod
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
    def definition(self) -> ToolDefinition:
        ...

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """Execute synchronous work, called by the agent on a worker thread.

        Implementations must support execution outside the event-loop thread.
        Blocking I/O should have a finite timeout because an executing thread
        cannot be forcibly cancelled.

        Args:
            **kwargs: Arguments supplied by the model for this tool call.

        Returns:
            Tool output to append to the conversation.
        """
        ...
