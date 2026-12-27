"""Abstract sandbox session contract shared by Python, shell, and media tools."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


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
