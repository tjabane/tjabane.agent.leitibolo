"""Core Agent interface and execution result."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_harness.agent.context import Context
from agent_harness.library.result import Result


@dataclass
class AgentResult:
    """Outcome and full event trace from one agent run."""

    result: Result[str, str]
    context: Context


class Agent(ABC):
    """Contract implemented by all concrete agent architectures."""

    @property
    @abstractmethod
    def instructions(self) -> str:
        """Return the effective system instructions for this agent."""
        ...

    @abstractmethod
    async def run(
        self,
        query: str,
        *,
        attachments: Sequence[Path] = (),
    ) -> AgentResult:
        """Execute one self-contained task and return its result and trace.

        Args:
            query: User prompt or task specification.
            attachments: Optional local file paths attached to this task.

        Returns:
            ``AgentResult`` containing ``Ok(answer)`` or ``Err(reason)`` and
            the recorded ``Context``.
        """
        ...
