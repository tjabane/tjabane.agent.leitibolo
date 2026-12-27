"""Transcribe local or sandbox audio files using the OpenAI Audio API."""

import asyncio
import math
import os
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.tools.sandbox import BaseSandboxSession

_DEFAULT_MODEL: str = "gpt-4o-mini-transcribe"
_MAX_FILE_BYTES: int = 25 * 1024 * 1024
_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".flac",
        ".m4a",
        ".mp3",
        ".mp4",
        ".mpeg",
        ".mpga",
        ".ogg",
        ".wav",
        ".webm",
    }
)


class AudioTranscriberTool(Tool):
    """Transcribe local or E2B sandbox audio files via OpenAI's Audio API."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        session: BaseSandboxSession | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Configure the transcription model, credentials, and optional sandbox.

        Args:
            model: OpenAI transcription model ID (for example,
                ``"gpt-4o-mini-transcribe"`` or ``"gpt-4o-transcribe"``).
            api_key: Explicit OpenAI API key, or None to read ``OPENAI_API_KEY``.
            session: Optional stateful E2B sandbox session for reading sandbox files.
            timeout: Finite positive per-request timeout in seconds.
            max_retries: Nonnegative SDK retry limit for transient errors.
            client: Optional caller-managed ``AsyncOpenAI`` client.

        Raises:
            ValueError: If model, timeout, or retry settings are invalid.
        """
        if not isinstance(model, str) or not model.strip():
            raise ValueError("An OpenAI transcription model ID is required.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Transcription timeout must be finite and positive.")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer.")
        self._model: str = model.strip()
        self._api_key: str | None = api_key
        self._session: BaseSandboxSession | None = session
        self._timeout: float = timeout
        self._max_retries: int = max_retries
        self._client: AsyncOpenAI | None = client

    @property
    def definition(self) -> ToolDefinition:
        """Return the audio transcriber's tool definition.

        Returns:
            The tool's name, description, and JSON schema parameters.
        """
        location: str = (
            "local or Python sandbox"
            if self._session is not None and self._session.stateful
            else "local"
        )
        return ToolDefinition(
            name="audio_transcriber",
            description=(
                f"Transcribe speech from a {location} audio file using the "
                "OpenAI Audio API. Supports .mp3, .mp4, .mpeg, .mpga, .m4a, "
                ".wav, .webm, .ogg, and .flac files up to 25 MB."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": f"Path to the {location} audio file.",
                    },
                    "prompt": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Optional context, vocabulary, or instructions to "
                            "guide transcription accuracy."
                        ),
                    },
                    "language": {
                        "type": "string",
                        "minLength": 2,
                        "description": (
                            "Optional ISO-639-1 language code (e.g. 'en') to "
                            "improve accuracy and latency."
                        ),
                    },
                },
                "required": ["file_path"],
                "additionalProperties": False,
            },
        )

    async def execute(self, **kwargs: Any) -> str:
        """Read an audio file and return its text transcript.

        Args:
            **kwargs: Tool arguments containing ``file_path`` and optional
                ``prompt`` and ``language``.

        Returns:
            The transcribed text from the audio file.

        Raises:
            TypeError: If required arguments are missing or extra arguments supplied.
            FileNotFoundError: If ``file_path`` does not point to a file.
            ValueError: If arguments, credentials, file type, or file size are
                invalid.
            RuntimeError: If the OpenAI transcription request fails or returns
                no text.
        """
        keys: set[str] = set(kwargs)
        if "file_path" not in keys or not keys <= {"file_path", "prompt", "language"}:
            raise TypeError(
                "audio_transcriber expects file_path and optional prompt and "
                "language arguments."
            )
        file_path: object = kwargs["file_path"]
        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("File path must be nonempty text.")

        prompt: str | None = _validate_optional_text(kwargs.get("prompt"), "Prompt")
        language: str | None = _validate_optional_text(
            kwargs.get("language"), "Language"
        )

        filename: str
        raw: bytes
        filename, raw = await asyncio.to_thread(self._read_audio, file_path)
        return await self._transcribe(
            filename=filename,
            data=raw,
            prompt=prompt,
            language=language,
        )

    def _read_audio(self, file_path: str) -> tuple[str, bytes]:
        """Load and validate raw audio bytes from disk or the E2B sandbox.

        Args:
            file_path: Local path or stateful E2B sandbox path.

        Returns:
            A ``(filename, raw_bytes)`` pair suitable for upload.

        Raises:
            FileNotFoundError: If the file cannot be found locally or in E2B.
            ValueError: If the extension is unsupported, or the file is empty
                or exceeds 25 MB.
        """
        path: Path = Path(file_path)
        extension: str = path.suffix.lower()
        if extension not in _SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported audio format: {extension or '(none)'}")
        raw: bytes = self._read_bytes(file_path)
        if not raw:
            raise ValueError(f"Audio file is empty: {file_path}")
        if len(raw) > _MAX_FILE_BYTES:
            raise ValueError(
                f"Audio file exceeds the 25 MB OpenAI API limit: {file_path}"
            )
        return path.name, raw

    def _read_bytes(self, file_path: str) -> bytes:
        """Load raw audio bytes from the local filesystem or E2B sandbox.

        Args:
            file_path: Local path or stateful E2B sandbox path.

        Returns:
            Raw bytes of the target file.

        Raises:
            FileNotFoundError: If the file cannot be found locally or in E2B.
        """
        local_path: Path = Path(file_path)
        if local_path.is_file():
            return local_path.read_bytes()
        if self._session is not None and self._session.stateful:
            try:
                with self._session.acquire() as sandbox:
                    data: bytes | bytearray = sandbox.files.read(
                        file_path, format="bytes"
                    )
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

    async def _transcribe(
        self,
        *,
        filename: str,
        data: bytes,
        prompt: str | None,
        language: str | None,
    ) -> str:
        """Send audio bytes to the OpenAI Audio Transcriptions API.

        Args:
            filename: Original filename with extension for format detection.
            data: Raw audio bytes.
            prompt: Optional transcription guidance text.
            language: Optional ISO-639-1 language code.

        Returns:
            Nonempty transcript text.

        Raises:
            ValueError: If ``OPENAI_API_KEY`` is missing and no client was injected.
            RuntimeError: If the API call fails or returns empty text.
        """
        options: dict[str, Any] = {
            "model": self._model,
            "file": (filename, data),
        }
        if prompt is not None:
            options["prompt"] = prompt
        if language is not None:
            options["language"] = language

        if self._client is not None:
            return await self._call_client(self._client, options)

        resolved_key: str | None = (
            self._api_key
            if self._api_key is not None
            else os.environ.get("OPENAI_API_KEY")
        )
        if not resolved_key or not resolved_key.strip():
            raise ValueError("Set OPENAI_API_KEY to use audio_transcriber.")

        client: AsyncOpenAI
        async with AsyncOpenAI(
            api_key=resolved_key,
            timeout=self._timeout,
            max_retries=self._max_retries,
        ) as client:
            return await self._call_client(client, options)

    @staticmethod
    async def _call_client(client: AsyncOpenAI, options: dict[str, Any]) -> str:
        """Invoke the SDK transcription endpoint and extract trimmed text.

        Args:
            client: Active ``AsyncOpenAI`` instance.
            options: Keyword arguments for ``audio.transcriptions.create``.

        Returns:
            Trimmed transcript text.

        Raises:
            RuntimeError: If the request fails or returns an empty transcript.
        """
        try:
            response: Any = await client.audio.transcriptions.create(**options)
        except Exception as error:
            raise RuntimeError(
                f"Audio transcription failed: {type(error).__name__}."
            ) from None
        text: Any = (
            response if isinstance(response, str) else getattr(response, "text", None)
        )
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Audio transcription returned no text.")
        return text.strip()


def _validate_optional_text(value: object, label: str) -> str | None:
    """Validate an optional nonempty string argument.

    Args:
        value: Raw argument value, or None if omitted.
        label: Human-readable field name for error messages.

    Returns:
        Trimmed string if provided, or None.

    Raises:
        ValueError: If provided and not nonempty text.
    """
    if value is None:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError(f"{label} must be nonempty text when provided.")
