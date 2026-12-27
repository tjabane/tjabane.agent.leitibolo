"""Unit tests for the unified MediaTool and Gemini/OpenAI providers."""

import asyncio
import os
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from PIL import Image

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ToolCall, ToolResult
from agent_harness.library.result import Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse
from agent_harness.tools import (
    BaseSandboxSession,
    GeminiMediaProvider,
    MediaInput,
    MediaKind,
    MediaTool,
    OpenAIMediaProvider,
)


class _DummyModelClient(ModelClient):
    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        raise NotImplementedError


class _FakeSandboxFiles:
    def __init__(self, files: dict[str, bytes]) -> None:
        self._files: dict[str, bytes] = files

    def read(self, path: str, format: str = "bytes") -> bytes:
        if path not in self._files:
            raise RuntimeError(f"No such file: {path}")
        return self._files[path]


class _FakeSandboxSession(BaseSandboxSession):
    def __init__(self, files: dict[str, bytes], *, stateful: bool = True) -> None:
        super().__init__(stateful=stateful)
        self._sandbox_files: _FakeSandboxFiles = _FakeSandboxFiles(files)

    @contextmanager
    def acquire(self) -> Iterator[Any]:
        class _Sandbox:
            files: _FakeSandboxFiles = self._sandbox_files

        yield _Sandbox()

    def stage_file(self, path: Path) -> str:
        return f"/home/user/{path.name}"

    def close(self) -> None:
        pass


class _FakeGeminiResponse:
    def __init__(self, text: str | None) -> None:
        self.text: str | None = text


class _FakeGeminiModels:
    def __init__(
        self,
        response: _FakeGeminiResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response: _FakeGeminiResponse = response or _FakeGeminiResponse("ok")
        self.error: Exception | None = error
        self.calls: list[dict[str, Any]] = []
        self.loop: asyncio.AbstractEventLoop | None = None

    async def generate_content(
        self, *, model: str, contents: list[Any]
    ) -> _FakeGeminiResponse:
        self.loop = asyncio.get_running_loop()
        self.calls.append({"model": model, "contents": contents})
        if self.error is not None:
            raise self.error
        return self.response


class _FakeGeminiClient:
    def __init__(
        self,
        response: _FakeGeminiResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.models: _FakeGeminiModels = _FakeGeminiModels(response, error)
        self.aio: Any = self


class _FakeOpenAIChatCompletions:
    def __init__(
        self,
        content: str | None = "image description",
        error: Exception | None = None,
    ) -> None:
        self.content: str | None = content
        self.error: Exception | None = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error

        class _Message:
            content: str | None = self.content

        class _Choice:
            message: _Message = _Message()

        class _Response:
            choices: list[_Choice] = [_Choice()]

        return _Response()


class _FakeOpenAITranscriptions:
    def __init__(
        self,
        text: str | None = "transcribed audio",
        error: Exception | None = None,
    ) -> None:
        self.text: str | None = text
        self.error: Exception | None = error
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error

        class _Response:
            text: str | None = self.text

        return _Response()


class _FakeOpenAIClient:
    def __init__(
        self,
        *,
        image_text: str | None = "image description",
        audio_text: str | None = "transcribed audio",
        image_error: Exception | None = None,
        audio_error: Exception | None = None,
    ) -> None:
        self.completions: _FakeOpenAIChatCompletions = _FakeOpenAIChatCompletions(
            image_text, image_error
        )
        self.transcriptions: _FakeOpenAITranscriptions = _FakeOpenAITranscriptions(
            audio_text, audio_error
        )

        class _Chat:
            completions: _FakeOpenAIChatCompletions = self.completions

        class _Audio:
            transcriptions: _FakeOpenAITranscriptions = self.transcriptions

        self.chat: _Chat = _Chat()
        self.audio: _Audio = _Audio()


def _make_png_bytes() -> bytes:
    image: Image.Image = Image.new("RGB", (4, 4), color=(10, 20, 30))
    buf: BytesIO = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class MediaToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify unified MediaTool routing, schema, sandbox I/O, and providers."""

    def test_definition_adapts_to_provider_modalities(self) -> None:
        gemini_tool: MediaTool = MediaTool(
            GeminiMediaProvider(client=_FakeGeminiClient()),  # type: ignore[arg-type]
        )
        gemini_props: set[str] = set(gemini_tool.definition.parameters["properties"])
        self.assertEqual(gemini_tool.definition.name, "media_reader")
        self.assertEqual(
            gemini_props,
            {"source", "prompt", "language", "start_offset", "end_offset", "fps"},
        )

        openai_tool: MediaTool = MediaTool(
            OpenAIMediaProvider(client=_FakeOpenAIClient()),  # type: ignore[arg-type]
        )
        openai_props: set[str] = set(openai_tool.definition.parameters["properties"])
        self.assertEqual(openai_props, {"source", "prompt", "language"})

    async def test_gemini_provider_handles_image_audio_video_and_youtube(self) -> None:
        fake: _FakeGeminiClient = _FakeGeminiClient(_FakeGeminiResponse("  answer  "))
        provider: GeminiMediaProvider = GeminiMediaProvider(
            model="gemini-3.5-flash",
            client=fake,  # type: ignore[arg-type]
        )
        session: _FakeSandboxSession = _FakeSandboxSession(
            {
                "/home/user/board.png": _make_png_bytes(),
                "/home/user/clip.mp3": b"ID3audio",
                "/home/user/movie.mp4": b"ftypmp42",
            }
        )
        tool: MediaTool = MediaTool(provider, session=session)

        img_out: str = await tool.execute(
            source="/home/user/board.png", prompt="What pieces?"
        )
        self.assertEqual(img_out, "answer")
        self.assertEqual(
            fake.models.calls[-1]["contents"][0].inline_data.mime_type, "image/png"
        )

        aud_out: str = await tool.execute(
            source="/home/user/clip.mp3", language="en", prompt="List ingredients."
        )
        self.assertEqual(aud_out, "answer")
        self.assertEqual(
            fake.models.calls[-1]["contents"][0].inline_data.mime_type, "audio/mpeg"
        )
        self.assertIn("en", fake.models.calls[-1]["contents"][1])

        vid_out: str = await tool.execute(
            source="/home/user/movie.mp4", start_offset="5s", end_offset="1:05", fps=2
        )
        self.assertEqual(vid_out, "answer")
        vid_part: Any = fake.models.calls[-1]["contents"][0]
        self.assertEqual(vid_part.inline_data.mime_type, "video/mp4")
        self.assertEqual(vid_part.video_metadata.start_offset, "5s")
        self.assertEqual(vid_part.video_metadata.end_offset, "65s")
        self.assertEqual(vid_part.video_metadata.fps, 2.0)

        yt_out: str = await tool.execute(
            source="https://youtu.be/L1vXCYZAYYM", start_offset="0:30", end_offset="45s"
        )
        self.assertEqual(yt_out, "answer")
        yt_part: Any = fake.models.calls[-1]["contents"][0]
        self.assertEqual(yt_part.file_data.file_uri, "https://youtu.be/L1vXCYZAYYM")
        self.assertEqual(yt_part.video_metadata.start_offset, "30s")
        self.assertEqual(yt_part.video_metadata.end_offset, "45s")

    async def test_openai_provider_handles_image_and_audio_and_rejects_video(
        self,
    ) -> None:
        fake: _FakeOpenAIClient = _FakeOpenAIClient(
            image_text="  a chess board  ",
            audio_text="  strawberries and sugar  ",
        )
        provider: OpenAIMediaProvider = OpenAIMediaProvider(
            vision_model="gpt-5.4-mini",
            audio_model="gpt-4o-mini-transcribe",
            client=fake,  # type: ignore[arg-type]
        )
        directory: str
        with TemporaryDirectory() as directory:
            img_path: Path = Path(directory) / "photo_no_ext"
            img_path.write_bytes(_make_png_bytes())
            aud_path: Path = Path(directory) / "note.mp3"
            aud_path.write_bytes(b"ID3data")
            vid_path: Path = Path(directory) / "clip.mp4"
            vid_path.write_bytes(b"ftypmp42")

            tool: MediaTool = MediaTool(provider)
            self.assertEqual(
                await tool.execute(source=str(img_path), prompt="Describe"),
                "a chess board",
            )
            self.assertEqual(fake.completions.calls[0]["model"], "gpt-5.4-mini")

            self.assertEqual(
                await tool.execute(
                    source=str(aud_path), prompt="Baking recipe", language="en"
                ),
                "strawberries and sugar",
            )
            self.assertEqual(
                fake.transcriptions.calls[0]["model"], "gpt-4o-mini-transcribe"
            )
            self.assertEqual(fake.transcriptions.calls[0]["language"], "en")

            with self.assertRaisesRegex(ValueError, "does not support video"):
                await tool.execute(source=str(vid_path))
            with self.assertRaisesRegex(ValueError, "does not support video"):
                await tool.execute(source="https://youtu.be/L1vXCYZAYYM")

    async def test_validation_and_missing_files(self) -> None:
        tool: MediaTool = MediaTool(
            GeminiMediaProvider(client=_FakeGeminiClient()),  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            await tool.execute()
        with self.assertRaises(TypeError):
            await tool.execute(source="a.png", extra=1)
        with self.assertRaises(ValueError):
            await tool.execute(source="   ")
        with self.assertRaisesRegex(ValueError, "Only YouTube URLs"):
            await tool.execute(source="https://vimeo.com/123")
        with self.assertRaisesRegex(ValueError, "end_offset must be greater"):
            await tool.execute(
                source="https://youtu.be/abc", start_offset="60s", end_offset="30s"
            )
        with self.assertRaisesRegex(ValueError, "fps"):
            await tool.execute(source="https://youtu.be/abc", fps=True)
        with self.assertRaises(FileNotFoundError):
            await tool.execute(source="/home/user/missing.mp3")

        directory: str
        with TemporaryDirectory() as directory:
            empty_audio: Path = Path(directory) / "empty.mp3"
            empty_audio.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Audio file is empty"):
                await tool.execute(source=str(empty_audio))

            bad_image: Path = Path(directory) / "notes.txt"
            bad_image.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot decode image"):
                await tool.execute(source=str(bad_image))

    async def test_provider_errors_surface_sanitized_http_status(self) -> None:
        class _GeminiStatusError(RuntimeError):
            code: int = 402

        gemini_fake: _FakeGeminiClient = _FakeGeminiClient(
            error=_GeminiStatusError("secret-body")
        )
        gemini_tool: MediaTool = MediaTool(
            GeminiMediaProvider(client=gemini_fake),  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(RuntimeError, r"_GeminiStatusError \(HTTP 402\)"):
            await gemini_tool.execute(source="https://youtu.be/L1vXCYZAYYM")

        class _OpenAIStatusError(RuntimeError):
            status_code: int = 429

        openai_fake: _FakeOpenAIClient = _FakeOpenAIClient(
            audio_error=_OpenAIStatusError("secret-body")
        )
        openai_provider: OpenAIMediaProvider = OpenAIMediaProvider(
            client=openai_fake,  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(RuntimeError, r"_OpenAIStatusError \(HTTP 429\)"):
            await openai_provider.inspect(
                MediaInput(
                    kind=MediaKind.AUDIO,
                    prompt="Transcribe",
                    data=b"ID3",
                    mime_type="audio/mpeg",
                    filename="clip.mp3",
                )
            )

    async def test_missing_api_keys_raise_value_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                await GeminiMediaProvider().inspect(
                    MediaInput(
                        kind=MediaKind.VIDEO,
                        prompt="Describe",
                        url="https://youtu.be/abc",
                    )
                )
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                await OpenAIMediaProvider().inspect(
                    MediaInput(
                        kind=MediaKind.AUDIO,
                        prompt="Transcribe",
                        data=b"ID3",
                        mime_type="audio/mpeg",
                        filename="a.mp3",
                    )
                )

    async def test_agent_awaits_media_tool_on_its_own_loop(self) -> None:
        fake: _FakeGeminiClient = _FakeGeminiClient(
            _FakeGeminiResponse("3 species observed")
        )
        tool: MediaTool = MediaTool(
            GeminiMediaProvider(client=fake),  # type: ignore[arg-type]
        )
        agent: Agent = Agent("", _DummyModelClient(), [tool])
        outcomes: list[ToolResult] = await agent._execute_tool_calls(
            [
                ToolCall(
                    "m-1",
                    "media_reader",
                    {"source": "https://www.youtube.com/watch?v=L1vXCYZAYYM"},
                )
            ]
        )
        self.assertEqual(outcomes[0].outcome, Ok("3 species observed"))
        self.assertIs(fake.models.loop, asyncio.get_running_loop())
