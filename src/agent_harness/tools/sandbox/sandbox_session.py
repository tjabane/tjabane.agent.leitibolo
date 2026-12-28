"""Backend-agnostic sandbox session contract and normalized execution types."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodeError:
    """Exception metadata captured from a sandbox Python execution."""

    name: str
    value: str
    traceback: str = ""


@dataclass(frozen=True)
class CodeResult:
    """Normalized outcome of executing one Python snippet in a sandbox."""

    stdout: str = ""
    stderr: str = ""
    results: tuple[str, ...] = ()
    error: CodeError | None = None


class SandboxSession(ABC):
    """Contract for managing a stateful or ephemeral Python execution sandbox."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure sandbox persistence and network policy.

        Args:
            stateful: Keep one sandbox instance alive until ``close()`` is called.
            internet: Allow outbound network access from the sandbox.
        """
        self.stateful: bool = stateful
        self.internet: bool = internet

    @abstractmethod
    def run_python(
        self,
        code: str,
        *,
        timeout: float = 20.0,
        on_stdout: Callable[[str], None] | None = None,
    ) -> CodeResult:
        """Execute Python code in the sandbox and return a normalized result.

        Args:
            code: Python source code to execute.
            timeout: Maximum execution time in seconds.
            on_stdout: Optional callback invoked for each streamed stdout chunk.

        Returns:
            Normalized ``CodeResult`` containing stdout, stderr, expression
            results, and any captured exception.
        """
        ...

    @abstractmethod
    def read_file(self, path: str) -> bytes:
        """Read raw bytes from a file inside the stateful sandbox.

        Args:
            path: Sandbox file path.

        Returns:
            Raw bytes of the file.

        Raises:
            ValueError: If the session is not stateful.
            FileNotFoundError: If the file does not exist in the sandbox.
        """
        ...

    @abstractmethod
    def write_file(self, path: str, data: bytes | str) -> None:
        """Write raw bytes or UTF-8 text into the stateful sandbox.

        Args:
            path: Sandbox file path.
            data: Content to write.

        Raises:
            ValueError: If the session is not stateful.
        """
        ...

    @abstractmethod
    def stage_file(self, path: Path) -> str:
        """Make a local host attachment available inside the stateful sandbox.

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
