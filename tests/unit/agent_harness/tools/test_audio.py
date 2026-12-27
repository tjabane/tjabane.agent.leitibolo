"""Test audio transcription via the OpenAI Audio API and sandbox fallback."""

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

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ToolCall, ToolResult
from agent_harness.library.result import Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse
from agent_harness.tools import AudioTranscriberTool


@dataclass(frozen=True)
class _FakeTranscription:
    """Minimal stand-in for OpenAI's Transcription response."""

    text: str


class _FakeTranscriptions:
    """Record transcription calls and return a configured response or error."""

    def __init__(self, response: Any = _FakeTranscription("hello world")) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response: Any = response
        self.error: Exception | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        self.loop = asyncio.get_running_loop()
        if self.error is not None:
            raise self.error
        return self.response


class _FakeOpenAIClient:
    """Minimal AsyncOpenAI stand-in exposing ``audio.transcriptions.create``."""

    def __init__(self, response: Any = _FakeTranscription("hello world")) -> None:
        self.transcriptions: _FakeTranscriptions = _FakeTranscriptions(response)
        self.audio: Any = MagicMock(transcriptions=self.transcriptions)


class _DummyModelClient(ModelClient):
    """Unused conversation model client for agent tool-execution tests."""

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        raise AssertionError("Audio transcription must not call chat generation.")


class AudioTranscriberToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify validation, OpenAI transcription requests, and sandbox reads."""

    async def test_transcribes_local_audio_with_optional_prompt_and_language(
        self,
    ) -> None:
        """Send filename, bytes, model, prompt, and language to OpenAI."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "memo.mp3"
            payload: bytes = b"ID3fake-mp3-bytes"
            path.write_bytes(payload)
            fake_client: _FakeOpenAIClient = _FakeOpenAIClient(
                _FakeTranscription("  strawberries, sugar, lemon juice  ")
            )
            tool: AudioTranscriberTool = AudioTranscriberTool(
                model="gpt-4o-transcribe",
                client=fake_client,  # type: ignore[arg-type]
            )
            transcript: str = await tool.execute(
                file_path=str(path),
                prompt="Pie filling ingredients.",
                language="en",
            )
            self.assertEqual(transcript, "strawberries, sugar, lemon juice")
            self.assertEqual(len(fake_client.transcriptions.calls), 1)
            call: dict[str, Any] = fake_client.transcriptions.calls[0]
            self.assertEqual(call["model"], "gpt-4o-transcribe")
            self.assertEqual(call["file"], ("memo.mp3", payload))
            self.assertEqual(call["prompt"], "Pie filling ingredients.")
            self.assertEqual(call["language"], "en")

    async def test_reads_audio_from_stateful_sandbox_session(self) -> None:
        """Fall back to the stateful E2B sandbox when the path is not local."""
        audio_bytes: bytes = b"RIFFfake-wav-bytes"
        fake_sandbox: MagicMock = MagicMock()
        fake_sandbox.files.read.return_value = audio_bytes

        class FakeSession:
            stateful: bool = True

            @contextmanager
            def acquire(self) -> Iterator[MagicMock]:
                yield fake_sandbox

        fake_client: _FakeOpenAIClient = _FakeOpenAIClient(
            _FakeTranscription("Page 12, 15, 21.")
        )
        tool: AudioTranscriberTool = AudioTranscriberTool(
            session=FakeSession(),  # type: ignore[arg-type]
            client=fake_client,  # type: ignore[arg-type]
        )
        transcript: str = await tool.execute(file_path="/home/user/Homework.wav")
        self.assertEqual(transcript, "Page 12, 15, 21.")
        fake_sandbox.files.read.assert_called_once_with(
            "/home/user/Homework.wav", format="bytes"
        )
        self.assertEqual(
            fake_client.transcriptions.calls[0]["file"], ("Homework.wav", audio_bytes)
        )
        self.assertIn("sandbox", tool.definition.description)

    async def test_sandbox_missing_file_raises_file_not_found(self) -> None:
        """Translate sandbox not-found errors into FileNotFoundError."""
        fake_sandbox: MagicMock = MagicMock()
        fake_sandbox.files.read.side_effect = RuntimeError("No such file or directory")

        class FakeSession:
            stateful: bool = True

            @contextmanager
            def acquire(self) -> Iterator[MagicMock]:
                yield fake_sandbox

        fake_client: _FakeOpenAIClient = _FakeOpenAIClient()
        tool: AudioTranscriberTool = AudioTranscriberTool(
            session=FakeSession(),  # type: ignore[arg-type]
            client=fake_client,  # type: ignore[arg-type]
        )
        with self.assertRaises(FileNotFoundError):
            await tool.execute(file_path="/home/user/missing.mp3")
        self.assertEqual(fake_client.transcriptions.calls, [])

    async def test_rejects_unsupported_empty_and_oversized_files(self) -> None:
        """Validate extension, nonemptiness, and 25 MB cap before calling OpenAI."""
        directory: str
        with TemporaryDirectory() as directory:
            fake_client: _FakeOpenAIClient = _FakeOpenAIClient()
            tool: AudioTranscriberTool = AudioTranscriberTool(
                client=fake_client,  # type: ignore[arg-type]
            )
            unsupported: Path = Path(directory) / "notes.txt"
            unsupported.write_text("hello", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported audio format"):
                await tool.execute(file_path=str(unsupported))

            empty_file: Path = Path(directory) / "empty.mp3"
            empty_file.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Audio file is empty"):
                await tool.execute(file_path=str(empty_file))

            oversized: Path = Path(directory) / "large.mp3"
            oversized.write_bytes(b"\x00" * (25 * 1024 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "25 MB"):
                await tool.execute(file_path=str(oversized))

            self.assertEqual(fake_client.transcriptions.calls, [])

    async def test_invalid_constructor_and_execute_arguments(self) -> None:
        """Reject invalid constructor settings and malformed execute arguments."""
        with self.assertRaises(ValueError):
            AudioTranscriberTool(model="   ")
        with self.assertRaises(ValueError):
            AudioTranscriberTool(timeout=0)
        with self.assertRaises(ValueError):
            AudioTranscriberTool(max_retries=-1)

        tool: AudioTranscriberTool = AudioTranscriberTool(
            client=_FakeOpenAIClient(),  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            await tool.execute()
        with self.assertRaises(TypeError):
            await tool.execute(file_path="clip.mp3", extra=True)
        with self.assertRaises(ValueError):
            await tool.execute(file_path=" ")
        with self.assertRaises(ValueError):
            await tool.execute(file_path="clip.mp3", prompt="  ")
        with self.assertRaises(ValueError):
            await tool.execute(file_path="clip.mp3", language=" ")

    async def test_missing_api_key_raises_value_error(self) -> None:
        """Require OPENAI_API_KEY when no explicit key or client is supplied."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "clip.mp3"
            path.write_bytes(b"ID3data")
            tool: AudioTranscriberTool = AudioTranscriberTool()
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                    await tool.execute(file_path=str(path))

    async def test_provider_errors_and_empty_transcript_raise_runtime_error(
        self,
    ) -> None:
        """Sanitize API errors and reject blank transcripts."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "clip.mp3"
            path.write_bytes(b"ID3data")

            failing_client: _FakeOpenAIClient = _FakeOpenAIClient()
            failing_client.transcriptions.error = ConnectionError("secret-body")
            failing_tool: AudioTranscriberTool = AudioTranscriberTool(
                client=failing_client,  # type: ignore[arg-type]
            )
            with self.assertRaisesRegex(RuntimeError, "ConnectionError"):
                await failing_tool.execute(file_path=str(path))

            class _StatusError(RuntimeError):
                status_code: int = 429

            failing_client.transcriptions.error = _StatusError("secret-body")
            with self.assertRaisesRegex(RuntimeError, r"_StatusError \(HTTP 429\)"):
                await failing_tool.execute(file_path=str(path))

            blank_client: _FakeOpenAIClient = _FakeOpenAIClient(
                _FakeTranscription("   ")
            )
            blank_tool: AudioTranscriberTool = AudioTranscriberTool(
                client=blank_client,  # type: ignore[arg-type]
            )
            with self.assertRaisesRegex(RuntimeError, "returned no text"):
                await blank_tool.execute(file_path=str(path))

    async def test_agent_awaits_audio_tool_on_its_own_loop(self) -> None:
        """Execute audio_transcriber directly on the agent's event loop."""
        directory: str
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "clip.mp3"
            path.write_bytes(b"ID3data")
            fake_client: _FakeOpenAIClient = _FakeOpenAIClient(
                _FakeTranscription("hello from agent")
            )
            tool: AudioTranscriberTool = AudioTranscriberTool(
                client=fake_client,  # type: ignore[arg-type]
            )
            agent: Agent = Agent("", _DummyModelClient(), [tool])
            outcomes: list[ToolResult] = await agent._execute_tool_calls(
                [ToolCall("audio-1", "audio_transcriber", {"file_path": str(path)})]
            )
            self.assertEqual(outcomes[0].outcome, Ok("hello from agent"))
            self.assertIs(fake_client.transcriptions.loop, asyncio.get_running_loop())
