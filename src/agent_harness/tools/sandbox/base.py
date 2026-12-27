"""Abstract sandbox session contract and shared base for sandbox-backed tools."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agent_harness.tools.base import Tool


class BaseSandboxSession(ABC):
    """Contract for managing a stateful or ephemeral execution sandbox."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure sandbox persistence and network policy.

        Args:
            stateful: Keep one sandbox instance alive until ``close()`` is called.
            internet: Allow outbound network access from the sandbox.
        """
        self.stateful: bool = stateful
        self.internet: bool = internet

    @abstractmethod
    @contextmanager
    def acquire(self) -> Iterator[Any]:
        """Yield a sandbox handle for one tool call.

        Yields:
            Active sandbox object implementing ``run_code``, ``files``, and
            ``commands``.
        """
        ...

    @abstractmethod
    def stage_file(self, path: Path) -> str:
        """Make a local attachment available inside the stateful sandbox.

        Args:
            path: Existing host file path to copy or upload.

        Returns:
            Path to the staged file inside the sandbox.

        Raises:
            ValueError: If the session is not stateful.
            OSError: If reading or staging the file fails.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Terminate the active sandbox and release its resources."""
        ...


class SandboxTool(Tool):
    """Base for tools that execute inside a shared sandbox session."""

    def __init__(
        self,
        *,
        session: BaseSandboxSession | None = None,
        stateful: bool = False,
        internet: bool = False,
    ) -> None:
        """Bind a tool to an existing session or create a lazy E2B session.

        Args:
            session: Shared session that owns sandbox and network settings.
            stateful: Keep the new sandbox until ``close()`` is called.
            internet: Enable outbound traffic for a new sandbox.
        """
        if session is None:
            from .e2b import SandboxSession

            session = SandboxSession(stateful=stateful, internet=internet)
        self.session: BaseSandboxSession = session

    def close(self) -> None:
        """Close the underlying session for all tools sharing it."""
        self.session.close()


def bounded_output(output: str, *, limit: int = 8000) -> str:
    """Limit model observations while preserving both ends of the output.

    Args:
        output: Raw text returned by a sandbox execution.
        limit: Maximum character length before middle truncation.

    Returns:
        A bounded observation string.
    """
    if len(output) > limit:
        half: int = limit // 2
        return output[:half] + "\n[output truncated]\n" + output[-half:]
    return output
