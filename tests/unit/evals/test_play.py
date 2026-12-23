"""Verify playground trace exports without contacting a model or sandbox."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from evals.config import ModelSettings
from evals.play.__main__ import run_question
from evals.play.trace import save_trace

from agent_harness.agent.agent import AgentResult
from agent_harness.agent.context import Context
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelResponse, StopReason


class PlaygroundTraceTests(unittest.TestCase):
    def test_retry_and_answer(self) -> None:
        context: Context = Context()
        code: str = "print('</script>')\nprint(42)"
        context.add_events(
            [
                UserMessage("Calculate"),
                ToolCall("a", "run_python", {"code": "1/0"}),
                ToolResult("a", Err("division by zero")),
                ToolCall("b", "run_python", {"code": code}),
                ToolResult("b", Ok("42")),
                ToolCall("c", "run_shell", {"command": "echo 42"}),
                ToolResult("c", Ok("Exit code: 0\n42")),
                ModelMessage("42"),
            ]
        )
        tmp: str
        with TemporaryDirectory() as tmp:
            viewer: Path = save_trace(
                AgentResult(Ok("42"), context),
                "Calculate",
                "Use Python",
                "test",
                1.5,
                Path(tmp),
            )
            folder: Path = viewer.parent
            self.assertEqual((folder / "code/step_01.py").read_text(), "1/0")
            self.assertEqual((folder / "code/step_02.py").read_text(), code)
            self.assertEqual((folder / "code/step_03.sh").read_text(), "echo 42")
            data: dict[str, Any] = json.loads((folder / "trace.json").read_text())
            self.assertEqual(data["report"]["metadata"]["system_prompt"], "Use Python")
            self.assertEqual(data["report"]["results"][0]["answer"], "42")
            events: list[dict[str, Any]] = data["traces"]["traces"][0]["events"]
            self.assertEqual(events[3]["code_file"], "code/step_02.py")
            html: str = viewer.read_text(encoding="utf-8")
            self.assertIn("division by zero", html)
            self.assertNotIn("print('</script>')", html)

    def test_failed_run_without_calls(self) -> None:
        context: Context = Context()
        context.add_event(UserMessage("Question"))
        tmp: str
        with TemporaryDirectory() as tmp:
            viewer: Path = save_trace(
                AgentResult(Err("Model failed"), context),
                "Question",
                "Prompt",
                "test",
                0.1,
                Path(tmp),
            )
            self.assertIn("Model failed", viewer.read_text(encoding="utf-8"))
            self.assertFalse(list((viewer.parent / "code").iterdir()))


class PlaygroundSessionTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict("os.environ", {"E2B_API_KEY": "test"})
    @patch("agent_harness.tools.python_runner.Sandbox.create")
    @patch("evals.agent_factory._create_model_client")
    async def test_cleanup_after_failure(
        self, client: MagicMock, create: MagicMock
    ) -> None:
        model: MagicMock = client.return_value.__aenter__.return_value
        model.generate = AsyncMock()
        model.generate.side_effect = [
            Ok(
                ModelResponse(
                    messages=[ToolCall("a", "run_python", {"code": "x = 1"})],
                    stop_reason=StopReason.TOOL_CALL,
                )
            ),
            RuntimeError("interrupted"),
        ]
        create.return_value.run_code.side_effect = TimeoutError
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await run_question("Question", "Use Python", ModelSettings("test"))
        create.assert_called_once_with(timeout=300, allow_internet_access=True)
        create.return_value.kill.assert_called_once()
