"""Core abstractions and I/O helpers for multimodal media inspection."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from agent_harness.tools.sandbox import BaseSandboxSession


class MediaKind(StrEnum):
    """Supported media modalities for ``MediaTool``."""

    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass(frozen=True)
class MediaInput:
    """Normalized media payload passed to a ``MediaProvider``."""

    kind: MediaKind
    prompt: str
    data: bytes | None = None
    mime_type: str | None = None
    filename: str | None = None
    url: str | None = None
    language: str | None = None
    start_offset: float | None = None
    end_offset: float | None = None
    fps: float | None = None


class MediaProvider(ABC):
    """Contract implemented by multimodal backends (e.g. Gemini, OpenAI)."""

    @property
    @abstractmethod
    def supported_kinds(self) -> frozenset[MediaKind]:
        """Return the set of ``MediaKind`` modalities this provider handles."""
        ...

    @abstractmethod
    async def inspect(self, media: MediaInput) -> str:
        """Analyze or transcribe a normalized media input and return text.

        Args:
            media: Validated media payload (bytes or URL) and prompt.

        Returns:
            Nonempty model response text.

        Raises:
            ValueError: If the modality, input fields, or credentials are invalid.
            RuntimeError: If the provider request fails or returns empty text.
        """
        ...


def read_file_bytes(
    file_path: str,
    session: BaseSandboxSession | None = None,
) -> bytes:
    """Load raw file bytes from the local filesystem or a stateful sandbox.

    Args:
        file_path: Local path or stateful sandbox path.
        session: Optional stateful sandbox session used when the file is not
            present on the local filesystem.

    Returns:
        Raw bytes of the target file.

    Raises:
        FileNotFoundError: If the file cannot be found locally or in the sandbox.
    """
    local_path: Path = Path(file_path)
    if local_path.is_file():
        return local_path.read_bytes()
    if session is not None and session.stateful:
        try:
            with session.acquire() as sandbox:
                data: bytes | bytearray = sandbox.files.read(file_path, format="bytes")
                return bytes(data)
        except FileNotFoundError:
            raise
        except Exception as error:
            message: str = str(error).lower()
            if (
                "not found" in message
                or "no such file" in message
                or "does not exist" in message
            ):
                raise FileNotFoundError(f"File not found: {file_path}") from error
            raise
    raise FileNotFoundError(f"File not found: {file_path}")


def format_api_error(action: str, error: Exception) -> str:
    """Format a sanitized provider error including any HTTP status code.

    Args:
        action: Human-readable action description (e.g. ``"Media analysis"``).
        error: Exception raised by the provider SDK.

    Returns:
        Sanitized error message without response bodies or credentials.
    """
    status: object = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    if isinstance(status, int) and 100 <= status <= 599:
        return f"{action} failed: {type(error).__name__} (HTTP {status})."
    return f"{action} failed: {type(error).__name__}."
