"""Gemini multimodal provider supporting images, audio, and video."""

import math
import os
from typing import Any

from google import genai
from google.genai import types

from ..media_provider import MediaInput, MediaKind, MediaProvider, format_api_error

_DEFAULT_MODEL: str = "gemini-3.5-flash"
_SUPPORTED_KINDS: frozenset[MediaKind] = frozenset(
    {MediaKind.IMAGE, MediaKind.AUDIO, MediaKind.VIDEO}
)


class GeminiMediaProvider(MediaProvider):
    """Inspect images, audio, video files, and YouTube URLs via the Gemini API."""

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        timeout: float = 180.0,
        client: genai.Client | None = None,
    ) -> None:
        """Configure the Gemini model, credentials, and timeout.

        Args:
            model: Gemini model ID (for example, ``"gemini-3.5-flash"``).
            api_key: Explicit Gemini API key, or None to read ``GEMINI_API_KEY``
                (falling back to ``GOOGLE_API_KEY``).
            timeout: Finite positive per-request timeout in seconds.
            client: Optional caller-managed ``google.genai.Client``.

        Raises:
            ValueError: If model or timeout settings are invalid.
        """
        if not isinstance(model, str) or not model.strip():
            raise ValueError("A Gemini model ID is required.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Gemini media timeout must be finite and positive.")
        self._model: str = model.strip()
        self._api_key: str | None = api_key
        self._timeout: float = timeout
        self._client: genai.Client | None = client

    @property
    def supported_kinds(self) -> frozenset[MediaKind]:
        """Return all supported modalities (image, audio, video)."""
        return _SUPPORTED_KINDS

    async def inspect(self, media: MediaInput) -> str:
        """Send an image, audio, or video payload to Gemini and return text.

        Args:
            media: Normalized media input.

        Returns:
            Nonempty response text from Gemini.

        Raises:
            ValueError: If credentials or required media fields are missing.
            RuntimeError: If the Gemini API call fails or returns no text.
        """
        part: types.Part = _build_part(media)
        prompt: str = media.prompt
        if media.kind is MediaKind.AUDIO and media.language:
            prompt = f"{prompt} (Spoken language ISO-639-1 code: {media.language}.)"
        contents: list[Any] = [part, prompt]

        if self._client is not None:
            return await self._call_aio(self._client.aio, contents)

        resolved_key: str | None = (
            self._api_key
            if self._api_key is not None
            else os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key or not resolved_key.strip():
            raise ValueError("Set GEMINI_API_KEY to use GeminiMediaProvider.")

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
                format_api_error("Gemini media analysis", error)
            ) from None
        text: Any = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Gemini media analysis returned no text.")
        return text.strip()


def _format_offset(seconds: float) -> str:
    """Format seconds as a Gemini protobuf duration string (e.g. ``'90s'``)."""
    if seconds.is_integer():
        return f"{int(seconds)}s"
    return f"{seconds:g}s"


def _build_video_metadata(media: MediaInput) -> types.VideoMetadata | None:
    """Build ``VideoMetadata`` if any clipping or FPS option is set."""
    if media.start_offset is None and media.end_offset is None and media.fps is None:
        return None
    fields: dict[str, Any] = {}
    if media.start_offset is not None:
        fields["start_offset"] = _format_offset(media.start_offset)
    if media.end_offset is not None:
        fields["end_offset"] = _format_offset(media.end_offset)
    if media.fps is not None:
        fields["fps"] = media.fps
    return types.VideoMetadata(**fields)


def _build_part(media: MediaInput) -> types.Part:
    """Convert a ``MediaInput`` into a Gemini ``types.Part``.

    Args:
        media: Normalized media input.

    Returns:
        Gemini ``Part`` wrapping a YouTube URI or inline media blob.

    Raises:
        ValueError: If required URL or byte payload fields are absent.
    """
    if media.kind is MediaKind.VIDEO and media.url is not None:
        return types.Part(
            file_data=types.FileData(file_uri=media.url),
            video_metadata=_build_video_metadata(media),
        )
    if media.data is None or not media.mime_type:
        raise ValueError(f"Missing binary payload for {media.kind.value} input.")
    video_metadata: types.VideoMetadata | None = (
        _build_video_metadata(media) if media.kind is MediaKind.VIDEO else None
    )
    return types.Part(
        inline_data=types.Blob(data=media.data, mime_type=media.mime_type),
        video_metadata=video_metadata,
    )
