"""Shared local/sandbox file reading and sanitized provider error formatting."""

from pathlib import Path

from agent_harness.tools.sandbox.base import BaseSandboxSession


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
        action: Human-readable action description (e.g. ``"Audio transcription"``).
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
