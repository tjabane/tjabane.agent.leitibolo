"""Test video analysis via the Gemini API for YouTube URLs and files."""

import asyncio
import os
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import MagicMock, patch

from google.genai import types

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ToolCall, ToolResult
from agent_harness.library.result import Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse
from agent_harness.tools import VideoReaderTool


@dataclass(frozen=True)
class _FakeResponse:
    """Minimal stand-in for Gemini's GenerateContentResponse."""

    text: str | None


class _FakeAsyncModels:
    """Record ``generate_content`` calls and return a configured response."""

    def __init__(self, response: Any = _FakeResponse("3 bird species")) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response: Any = response
        self.error: Exception | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        self.loop = asyncio.get_running_loop()
        if self.error is not None:
            raise self.error
        return self.response


class _FakeGeminiClient:
    """Minimal ``google.genai.Client`` stand-in exposing ``aio.models``."""

    def __init__(self, response: Any = _FakeResponse("3 bird species")) -> None:
        self.models: _FakeAsyncModels = _FakeAsyncModels(response)
        self.aio: Any = MagicMock(models=self.models)


class _DummyModelClient(ModelClient):
    """Unused conversation model client for agent tool-execution tests."""

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        raise AssertionError("Video analysis must not call chat generation.")


class VideoReaderToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify YouTube URLs, local/sandbox video files, clipping, and validation."""

    async def test_analyzes_youtube_url_with_clipping_and_fps(self) -> None:
        """Send a YouTube URI with normalized offsets and FPS to Gemini."""
        fake_client: _FakeGeminiClient = _FakeGeminiClient(
            _FakeResponse("  Extremely  ")
        )
        tool: VideoReaderTool = VideoReaderTool(
            model="gemini-2.5-pro",
            client=fake_client,  # type: ignore[arg-type]
        )
        url: str = "https://www.youtube.com/watch?v=1htKBjuUWec"
        result: str = await tool.execute(
            source=url,
            prompt="What does Teal'c say?",
            start_offset="1:30",
            end_offset="00:02:15",
            fps=2,
        )
        self.assertEqual(result, "Extremely")
        self.assertEqual(len(fake_client.models.calls), 1)
        call: dict[str, Any] = fake_client.models.calls[0]
        self.assertEqual(call["model"], "gemini-2.5-pro")
        video_part: types.Part = call["contents"][0]
        self.assertEqual(call["contents"][1], "What does Teal'c say?")
        self.assertIsNotNone(video_part.file_data)
        assert video_part.file_data is not None
        self.assertEqual(video_part.file_data.file_uri, url)
        self.assertIsNotNone(video_part.video_metadata)
        assert video_part.video_metadata is not None
        self.assertEqual(video_part.video_metadata.start_offset, "90s")
        self.assertEqual(video_part.video_metadata.end_offset, "135s")
        self.assertEqual(video_part.video_metadata.fps, 2.0)

    async def test_reads_local_and_sandbox_video_files(self) -> None:
        """Read local video files and fall back to a stateful E2B sandbox."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "clip.mp4"
            payload: bytes = b"\x00\x00\x00\x18ftypmp42"
            path.write_bytes(payload)
            fake_client: _FakeGeminiClient = _FakeGeminiClient(
                _FakeResponse("A bird lands on a branch.")
            )
            tool: VideoReaderTool = VideoReaderTool(
                client=fake_client,  # type: ignore[arg-type]
            )
            result: str = await tool.execute(source=str(path))
            self.assertEqual(result, "A bird lands on a branch.")
            part: types.Part = fake_client.models.calls[0]["contents"][0]
            assert part.inline_data is not None
            self.assertEqual(part.inline_data.mime_type, "video/mp4")
            self.assertEqual(part.inline_data.data, payload)
            self.assertIsNone(part.video_metadata)

        sandbox_bytes: bytes = b"webm-bytes"
        fake_sandbox: MagicMock = MagicMock()
        fake_sandbox.files.read.return_value = sandbox_bytes

        class FakeSession:
            stateful: bool = True

            @contextmanager
            def acquire(self) -> Iterator[MagicMock]:
                yield fake_sandbox

        sandbox_client: _FakeGeminiClient = _FakeGeminiClient(
            _FakeResponse("Sandbox clip description")
        )
        sandbox_tool: VideoReaderTool = VideoReaderTool(
            session=FakeSession(),  # type: ignore[arg-type]
            client=sandbox_client,  # type: ignore[arg-type]
        )
        sandbox_result: str = await sandbox_tool.execute(
            source="/home/user/demo.webm", prompt="Describe this clip."
        )
        self.assertEqual(sandbox_result, "Sandbox clip description")
        fake_sandbox.files.read.assert_called_once_with(
            "/home/user/demo.webm", format="bytes"
        )
        self.assertIn("sandbox", sandbox_tool.definition.description)

    async def test_sandbox_missing_file_raises_file_not_found(self) -> None:
        """Translate sandbox not-found errors into FileNotFoundError."""
        fake_sandbox: MagicMock = MagicMock()
        fake_sandbox.files.read.side_effect = RuntimeError("No such file")

        class FakeSession:
            stateful: bool = True

            @contextmanager
            def acquire(self) -> Iterator[MagicMock]:
                yield fake_sandbox

        fake_client: _FakeGeminiClient = _FakeGeminiClient()
        tool: VideoReaderTool = VideoReaderTool(
            session=FakeSession(),  # type: ignore[arg-type]
            client=fake_client,  # type: ignore[arg-type]
        )
        with self.assertRaises(FileNotFoundError):
            await tool.execute(source="/home/user/missing.mp4")
        self.assertEqual(fake_client.models.calls, [])

    async def test_rejects_invalid_urls_formats_sizes_and_offsets(self) -> None:
        """Validate source URLs, file constraints, offsets, and FPS before API call."""
        fake_client: _FakeGeminiClient = _FakeGeminiClient()
        tool: VideoReaderTool = VideoReaderTool(
            client=fake_client,  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(ValueError, "Only YouTube URLs"):
            await tool.execute(source="https://vimeo.com/123456")

        url: str = "https://youtu.be/L1vXCYZAYYM"
        with self.assertRaisesRegex(ValueError, "end_offset must be greater"):
            await tool.execute(source=url, start_offset="60s", end_offset="30s")
        with self.assertRaisesRegex(ValueError, "start_offset"):
            await tool.execute(source=url, start_offset="not-a-time")
        with self.assertRaisesRegex(ValueError, "fps"):
            await tool.execute(source=url, fps=0)
        with self.assertRaisesRegex(ValueError, "fps"):
            await tool.execute(source=url, fps=25)
        with self.assertRaisesRegex(ValueError, "fps"):
            await tool.execute(source=url, fps=True)

        directory: str
        with TemporaryDirectory() as directory:
            bad_ext: Path = Path(directory) / "notes.txt"
            bad_ext.write_text("hi", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported video format"):
                await tool.execute(source=str(bad_ext))

            empty_vid: Path = Path(directory) / "empty.mp4"
            empty_vid.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Video file is empty"):
                await tool.execute(source=str(empty_vid))

            oversized: Path = Path(directory) / "big.mp4"
            oversized.write_bytes(b"\x00" * (20 * 1024 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "20 MB"):
                await tool.execute(source=str(oversized))

        self.assertEqual(fake_client.models.calls, [])

    async def test_invalid_constructor_and_execute_arguments(self) -> None:
        """Reject invalid constructor settings and malformed execute arguments."""
        with self.assertRaises(ValueError):
            VideoReaderTool(model="  ")
        with self.assertRaises(ValueError):
            VideoReaderTool(timeout=-5)

        tool: VideoReaderTool = VideoReaderTool(
            client=_FakeGeminiClient(),  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            await tool.execute()
        with self.assertRaises(TypeError):
            await tool.execute(source="https://youtu.be/abc", extra=1)
        with self.assertRaises(ValueError):
            await tool.execute(source="  ")
        with self.assertRaises(ValueError):
            await tool.execute(source="https://youtu.be/abc", prompt="   ")

    async def test_missing_api_key_raises_value_error(self) -> None:
        """Require GEMINI_API_KEY when no explicit key or client is supplied."""
        tool: VideoReaderTool = VideoReaderTool()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                await tool.execute(source="https://youtu.be/L1vXCYZAYYM")

    async def test_provider_errors_and_empty_response_raise_runtime_error(self) -> None:
        """Sanitize API errors and reject blank model responses."""
        failing_client: _FakeGeminiClient = _FakeGeminiClient()
        failing_client.models.error = ConnectionError("sensitive-payload")
        failing_tool: VideoReaderTool = VideoReaderTool(
            client=failing_client,  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(RuntimeError, "ConnectionError"):
            await failing_tool.execute(source="https://youtu.be/L1vXCYZAYYM")

        class _ApiStatusError(RuntimeError):
            code: int = 402

        failing_client.models.error = _ApiStatusError("sensitive-payload")
        with self.assertRaisesRegex(RuntimeError, r"_ApiStatusError \(HTTP 402\)"):
            await failing_tool.execute(source="https://youtu.be/L1vXCYZAYYM")

        blank_client: _FakeGeminiClient = _FakeGeminiClient(_FakeResponse("   "))
        blank_tool: VideoReaderTool = VideoReaderTool(
            client=blank_client,  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(RuntimeError, "returned no text"):
            await blank_tool.execute(source="https://youtu.be/L1vXCYZAYYM")

    async def test_agent_awaits_video_tool_on_its_own_loop(self) -> None:
        """Execute video_reader directly on the agent's event loop."""
        fake_client: _FakeGeminiClient = _FakeGeminiClient(
            _FakeResponse("3 species observed")
        )
        tool: VideoReaderTool = VideoReaderTool(
            client=fake_client,  # type: ignore[arg-type]
        )
        agent: Agent = Agent("", _DummyModelClient(), [tool])
        outcomes: list[ToolResult] = await agent._execute_tool_calls(
            [
                ToolCall(
                    "vid-1",
                    "video_reader",
                    {"source": "https://www.youtube.com/watch?v=L1vXCYZAYYM"},
                )
            ]
        )
        self.assertEqual(outcomes[0].outcome, Ok("3 species observed"))
        self.assertIs(fake_client.models.loop, asyncio.get_running_loop())
