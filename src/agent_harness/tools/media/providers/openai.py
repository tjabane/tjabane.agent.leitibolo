"""OpenAI multimodal provider supporting images and audio transcription."""

import base64
import math
import os
from typing import Any

from openai import AsyncOpenAI

from ..media_provider import MediaInput, MediaKind, MediaProvider, format_api_error

_DEFAULT_VISION_MODEL: str = "gpt-5.4-mini"
_DEFAULT_AUDIO_MODEL: str = "gpt-4o-mini-transcribe"
_SUPPORTED_KINDS: frozenset[MediaKind] = frozenset({MediaKind.IMAGE, MediaKind.AUDIO})


class OpenAIMediaProvider(MediaProvider):
    """Inspect images via Chat Completions and transcribe audio via Audio API."""

    def __init__(
        self,
        *,
        vision_model: str = _DEFAULT_VISION_MODEL,
        audio_model: str = _DEFAULT_AUDIO_MODEL,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        max_tokens: int = 2048,
        client: AsyncOpenAI | None = None,
    ) -> None:
        """Configure OpenAI vision/audio models, credentials, and retry limits.

        Args:
            vision_model: OpenAI vision-capable chat model ID.
            audio_model: OpenAI audio transcription model ID.
            api_key: Explicit OpenAI API key, or None to read ``OPENAI_API_KEY``.
            timeout: Finite positive per-request timeout in seconds.
            max_retries: Nonnegative SDK retry limit for transient errors.
            max_tokens: Maximum completion tokens for image inspection.
            client: Optional caller-managed ``AsyncOpenAI`` client.

        Raises:
            ValueError: If model IDs, timeout, retry, or token limits are invalid.
        """
        if not isinstance(vision_model, str) or not vision_model.strip():
            raise ValueError("An OpenAI vision model ID is required.")
        if not isinstance(audio_model, str) or not audio_model.strip():
            raise ValueError("An OpenAI audio transcription model ID is required.")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("OpenAI media timeout must be finite and positive.")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer.")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")
        self._vision_model: str = vision_model.strip()
        self._audio_model: str = audio_model.strip()
        self._api_key: str | None = api_key
        self._timeout: float = timeout
        self._max_retries: int = max_retries
        self._max_tokens: int = max_tokens
        self._client: AsyncOpenAI | None = client

    @property
    def supported_kinds(self) -> frozenset[MediaKind]:
        """Return supported modalities (image and audio)."""
        return _SUPPORTED_KINDS

    async def inspect(self, media: MediaInput) -> str:
        """Inspect an image or transcribe an audio file using OpenAI.

        Args:
            media: Normalized media input.

        Returns:
            Model description or audio transcript text.

        Raises:
            ValueError: If the modality is unsupported or credentials are missing.
            RuntimeError: If the OpenAI API call fails or returns empty text.
        """
        if media.kind not in _SUPPORTED_KINDS:
            raise ValueError(
                f"OpenAIMediaProvider does not support {media.kind.value} inputs."
            )
        if media.data is None:
            raise ValueError(f"Missing binary payload for {media.kind.value} input.")

        if self._client is not None:
            return await self._dispatch(self._client, media)

        resolved_key: str | None = (
            self._api_key
            if self._api_key is not None
            else os.environ.get("OPENAI_API_KEY")
        )
        if not resolved_key or not resolved_key.strip():
            raise ValueError("Set OPENAI_API_KEY to use OpenAIMediaProvider.")

        client: AsyncOpenAI
        async with AsyncOpenAI(
            api_key=resolved_key,
            timeout=self._timeout,
            max_retries=self._max_retries,
        ) as client:
            return await self._dispatch(client, media)

    async def _dispatch(self, client: AsyncOpenAI, media: MediaInput) -> str:
        """Route a validated media request to OpenAI's image or audio endpoint."""
        if media.kind is MediaKind.IMAGE:
            return await self._inspect_image(client, media)
        return await self._transcribe_audio(client, media)

    async def _inspect_image(self, client: AsyncOpenAI, media: MediaInput) -> str:
        """Send a base64 PNG data URL to OpenAI Chat Completions."""
        assert media.data is not None
        mime_type: str = media.mime_type or "image/png"
        encoded: str = base64.b64encode(media.data).decode("ascii")
        data_url: str = f"data:{mime_type};base64,{encoded}"
        try:
            response: Any = await client.chat.completions.create(
                model=self._vision_model,
                max_completion_tokens=self._max_tokens,
                store=False,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": media.prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url, "detail": "high"},
                            },
                        ],
                    }
                ],
            )
        except Exception as error:
            raise RuntimeError(
                format_api_error("OpenAI image inspection", error)
            ) from None
        choices: Any = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("OpenAI image inspection returned no choices.")
        content: Any = getattr(choices[0].message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI image inspection returned no text.")
        return content.strip()

    async def _transcribe_audio(self, client: AsyncOpenAI, media: MediaInput) -> str:
        """Send raw audio bytes to OpenAI's Audio Transcriptions API."""
        assert media.data is not None
        filename: str = media.filename or "audio.mp3"
        options: dict[str, Any] = {
            "model": self._audio_model,
            "file": (filename, media.data),
        }
        if media.prompt:
            options["prompt"] = media.prompt
        if media.language is not None:
            options["language"] = media.language
        try:
            response: Any = await client.audio.transcriptions.create(**options)
        except Exception as error:
            raise RuntimeError(
                format_api_error("OpenAI audio transcription", error)
            ) from None
        text: Any = (
            response if isinstance(response, str) else getattr(response, "text", None)
        )
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("OpenAI audio transcription returned no text.")
        return text.strip()
