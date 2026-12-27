"""Analyze YouTube videos and local or sandbox video files using Gemini."""

import asyncio
import math
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import ParseResult, urlparse

from google import genai
from google.genai import types

from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.tools.sandbox import BaseSandboxSession

_DEFAULT_MODEL: str = "gemini-3.5-flash"
_DEFAULT_PROMPT: str = (
    "Describe what happens in this video in detail, including visual elements, "
    "on-screen text, and spoken dialogue or narration."
)
_MAX_INLINE_BYTES: int = 20 * 1024 * 1024
_MAX_FPS: float = 24.0
_YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}
)
_VIDEO_MIME_TYPES: dict[str, str] = {
    ".3gp": "video/3gpp",
    ".avi": "video/avi",
    ".flv": "video/x-flv",
    ".mov": "video/mov",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpg",
    ".webm": "video/webm",
    ".wmv": "video/wmv",
}
_SECONDS_RE: re.Pattern[str] = re.compile(r"^\s*(\d+(?:\.\d+)?)s?\s*$", re.IGNORECASE)
_HMS_RE: re.Pattern[str] = re.compile(r"^\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)\s*$")


class VideoReaderTool(Tool):
    """Inspect YouTube URLs or local/sandbox video files via the Gemini API."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        session: BaseSandboxSession | None = None,
        timeout: float = 180.0,
        client: genai.Client | None = None,
    ) -> None:
        """Configure the Gemini video model, credentials, and optional sandbox.

        Args:
            model: Gemini model ID (for example, ``"gemini-3.5-flash"``).
            api_key: Explicit Gemini API key, or None to read ``GEMINI_API_KEY``
                (falling back to ``GOOGLE_API_KEY``).
            session: Optional stateful E2B sandbox session for reading sandbox files.
            timeout: Finite positive per-request timeout in seconds.
            client: Optional caller-managed ``google.genai.Client``.

        Raises:
            ValueError: If model or timeout settings are invalid.
        """
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A Gemini model ID is required.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Video analysis timeout must be finite and positive.")
        self._model: str = model.strip()
        self._api_key: str | None = api_key
        self._session: BaseSandboxSession | None = session
        self._timeout: float = timeout
        self._client: genai.Client | None = client

    @property
    def definition(self) -> ToolDefinition:
        """Return the video reader's tool definition.

        Returns:
            The tool's name, description, and JSON schema parameters.
        """
        location: str = (
            "local or Python sandbox"
            if self._session is not None and self._session.stateful
            else "local"
        )
        return ToolDefinition(
            name="video_reader",
            description=(
                f"Analyze a YouTube URL or a {location} video file (both visuals "
                "and audio/speech) using Gemini. Supports optional start_offset, "
                "end_offset, and fps clipping to inspect specific timestamps or "
                "fast visual details. Local/sandbox video files are supported up "
                "to 20 MB."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            f"A YouTube URL or path to a {location} video file."
                        ),
                    },
                    "prompt": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Optional specific question or instructions for "
                            "analyzing the video's visuals and/or audio."
                        ),
                    },
                    "start_offset": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Optional start timestamp (e.g. '30s', '1:30', or "
                            "'00:01:30') to begin video analysis."
                        ),
                    },
                    "end_offset": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Optional end timestamp (e.g. '45s', '2:15', or "
                            "'00:02:15') to stop video analysis."
                        ),
                    },
                    "fps": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": _MAX_FPS,
                        "description": (
                            "Optional frame sampling rate in frames per second "
                            "(0 < fps <= 24). Use >1 for fast visual changes or "
                            "<1 for long videos."
                        ),
                    },
                },
                "required": ["source"],
                "additionalProperties": False,
            },
        )

    async def execute(self, **kwargs: Any) -> str:
        """Analyze a YouTube video or local/sandbox video file with Gemini.

        Args:
            **kwargs: Tool arguments containing ``source`` and optional
                ``prompt``, ``start_offset``, ``end_offset``, and ``fps``.

        Returns:
            Gemini's text response answering the prompt for the video.

        Raises:
            TypeError: If required arguments are missing or extra arguments supplied.
            FileNotFoundError: If a file path does not point to an existing file.
            ValueError: If arguments, credentials, URL, timestamps, file type, or
                file size are invalid.
            RuntimeError: If the Gemini API request fails or returns no text.
        """
        allowed: set[str] = {"source", "prompt", "start_offset", "end_offset", "fps"}
        keys: set[str] = set(kwargs)
        if "source" not in keys or not keys <= allowed:
            raise TypeError(
                "video_reader expects source and optional prompt, start_offset, "
                "end_offset, and fps arguments."
            )
        source_arg: object = kwargs["source"]
        if not isinstance(source_arg, str) or not source_arg.strip():
            raise ValueError("Source must be a nonempty YouTube URL or file path.")
        source: str = source_arg.strip()

        prompt_arg: object = kwargs.get("prompt")
        prompt: str
        if prompt_arg is None:
            prompt = _DEFAULT_PROMPT
        elif isinstance(prompt_arg, str) and prompt_arg.strip():
            prompt = prompt_arg.strip()
        else:
            raise ValueError("Prompt must be nonempty text when provided.")

        start_sec: float | None = _parse_offset(
            kwargs.get("start_offset"), "start_offset"
        )
        end_sec: float | None = _parse_offset(kwargs.get("end_offset"), "end_offset")
        if start_sec is not None and end_sec is not None and end_sec <= start_sec:
            raise ValueError("end_offset must be greater than start_offset.")

        fps: float | None = _parse_fps(kwargs.get("fps"))
        video_metadata: types.VideoMetadata | None = _build_video_metadata(
            start_sec=start_sec, end_sec=end_sec, fps=fps
        )

        video_part: types.Part
        if _is_http_url(source):
            if not _is_youtube_url(source):
                raise ValueError(
                    "Only YouTube URLs or local/sandbox video file paths are supported."
                )
            video_part = types.Part(
                file_data=types.FileData(file_uri=source),
                video_metadata=video_metadata,
            )
        else:
            mime_type: str
            raw: bytes
            mime_type, raw = await asyncio.to_thread(self._read_video, source)
            video_part = types.Part(
                inline_data=types.Blob(data=raw, mime_type=mime_type),
                video_metadata=video_metadata,
            )

        return await self._analyze(video_part=video_part, prompt=prompt)

    def _read_video(self, file_path: str) -> tuple[str, bytes]:
        """Load and validate raw video bytes from disk or the E2B sandbox.

        Args:
            file_path: Local path or stateful E2B sandbox path.

        Returns:
            A ``(mime_type, raw_bytes)`` pair ready for inline upload.

        Raises:
            FileNotFoundError: If the file cannot be found locally or in E2B.
            ValueError: If the extension is unsupported, or the file is empty
                or exceeds 20 MB.
        """
        extension: str = Path(file_path).suffix.lower()
        mime_type: str | None = _VIDEO_MIME_TYPES.get(extension)
        if mime_type is None:
            raise ValueError(f"Unsupported video format: {extension or '(none)'}")
        raw: bytes = self._read_bytes(file_path)
        if not raw:
            raise ValueError(f"Video file is empty: {file_path}")
        if len(raw) > _MAX_INLINE_BYTES:
            raise ValueError(
                f"Video file exceeds the 20 MB inline Gemini limit: {file_path}"
            )
        return mime_type, raw

    def _read_bytes(self, file_path: str) -> bytes:
        """Load raw video bytes from the local filesystem or E2B sandbox.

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

    async def _analyze(self, *, video_part: types.Part, prompt: str) -> str:
        """Send the video part and prompt to Gemini and return the text answer.

        Args:
            video_part: Gemini ``Part`` wrapping a YouTube URI or inline video blob.
            prompt: Analysis instructions for Gemini.

        Returns:
            Nonempty response text from Gemini.

        Raises:
            ValueError: If ``GEMINI_API_KEY`` is missing and no client was injected.
            RuntimeError: If the Gemini API fails or returns empty text.
        """
        contents: list[Any] = [video_part, prompt]
        if self._client is not None:
            return await self._call_aio(self._client.aio, contents)

        resolved_key: str | None = (
            self._api_key
            if self._api_key is not None
            else os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key or not resolved_key.strip():
            raise ValueError("Set GEMINI_API_KEY to use video_reader.")

        timeout_ms: int = max(1, int(self._timeout * 1000))
        client: genai.Client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        aclient: Any
        async with client.aio as aclient:
            return await self._call_aio(aclient, contents)

    async def _call_aio(self, aclient: Any, contents: list[Any]) -> str:
        """Invoke ``aclient.models.generate_content`` and extract trimmed text.

        Args:
            aclient: Async Gemini client interface.
            contents: Multimodal request parts.

        Returns:
            Trimmed response text.

        Raises:
            RuntimeError: If the API call fails or returns no text.
        """
        try:
            response: Any = await aclient.models.generate_content(
                model=self._model,
                contents=contents,
            )
        except Exception as error:
            raise RuntimeError(
                f"Video analysis failed: {type(error).__name__}."
            ) from None
        text: Any = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Video analysis returned no text.")
        return text.strip()


def _is_http_url(value: str) -> bool:
    """Return True if value starts with an http(s) URL scheme."""
    parsed: ParseResult = urlparse(value)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _is_youtube_url(value: str) -> bool:
    """Return True if value is a supported YouTube URL."""
    parsed: ParseResult = urlparse(value)
    host: str = (parsed.hostname or "").lower()
    return parsed.scheme.lower() in {"http", "https"} and host in _YOUTUBE_HOSTS


def _parse_offset(value: object, label: str) -> float | None:
    """Parse a timestamp offset like ``'30s'`` or ``'1:30'`` into seconds.

    Args:
        value: Raw timestamp string, or None if omitted.
        label: Parameter name for error messages.

    Returns:
        Nonnegative offset in seconds, or None.

    Raises:
        ValueError: If the offset is malformed or negative.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty timestamp string.")
    match: re.Match[str] | None = _SECONDS_RE.match(value)
    if match is not None:
        seconds: float = float(match.group(1))
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{label} must be a nonnegative timestamp.")
        return seconds
    hms: re.Match[str] | None = _HMS_RE.match(value)
    if hms is not None:
        hours: int = int(hms.group(1)) if hms.group(1) is not None else 0
        minutes: int = int(hms.group(2))
        secs: float = float(hms.group(3))
        if minutes >= 60 or secs >= 60:
            raise ValueError(f"{label} has out-of-range minutes or seconds: {value!r}")
        return hours * 3600.0 + minutes * 60.0 + secs
    raise ValueError(
        f"{label} must be formatted like '30s', '1:30', or '00:01:30': {value!r}"
    )


def _format_offset(seconds: float) -> str:
    """Format seconds as a Gemini protobuf duration string (e.g. ``'90s'``)."""
    if seconds.is_integer():
        return f"{int(seconds)}s"
    return f"{seconds:g}s"


def _parse_fps(value: object) -> float | None:
    """Validate an optional frame sampling rate in ``(0, 24]``.

    Args:
        value: Numeric FPS value, or None if omitted.

    Returns:
        Validated float FPS, or None.

    Raises:
        ValueError: If provided and not a finite number in ``(0, 24]``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("fps must be a number in (0, 24].")
    fps: float = float(value)
    if not math.isfinite(fps) or fps <= 0 or fps > _MAX_FPS:
        raise ValueError("fps must be a finite number in (0, 24].")
    return fps


def _build_video_metadata(
    *,
    start_sec: float | None,
    end_sec: float | None,
    fps: float | None,
) -> types.VideoMetadata | None:
    """Build a ``VideoMetadata`` object if any clipping or FPS option is set."""
    if start_sec is None and end_sec is None and fps is None:
        return None
    fields: dict[str, Any] = {}
    if start_sec is not None:
        fields["start_offset"] = _format_offset(start_sec)
    if end_sec is not None:
        fields["end_offset"] = _format_offset(end_sec)
    if fps is not None:
        fields["fps"] = fps
    return types.VideoMetadata(**fields)
