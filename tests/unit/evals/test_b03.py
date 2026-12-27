"""Offline checks for per-question attachment isolation in B03."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock, patch

from e2b import SandboxUnreachableException
from evals.evaluator import EvalResult, _run_task
from evals.gaia import GaiaTask

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ModelMessage
from agent_harness.library.result import Ok
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.tools import E2BSandboxSession, PythonTool


@patch.dict("os.environ", {"E2B_API_KEY": "test"})
@patch("agent_harness.tools.sandbox.backends.e2b.Sandbox.create")
class AttachmentTests(unittest.IsolatedAsyncioTestCase):
    async def test_verify_and_isolate_each_upload(self, create: MagicMock) -> None:
        client: AsyncMock = AsyncMock(spec=ModelClient)
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")])
        )
        agent: Agent = Agent(
            "Test",
            client,
            [PythonTool(session=E2BSandboxSession(stateful=True, internet=True))],
        )
        unreachable: MagicMock = MagicMock()
        unreachable.files.write.side_effect = SandboxUnreachableException("offline")
        bad: MagicMock = MagicMock()
        good: MagicMock = MagicMock()
        create.side_effect = [bad, unreachable, good]
        bad.files.read.return_value = b"corrupt"
        good.files.read.return_value = bytearray(b"input")
        tmp: str
        with TemporaryDirectory() as tmp:
            path: Path = Path(tmp) / "example.xlsx"
            path.write_bytes(b"input")
            task: GaiaTask = GaiaTask(
                "id", "Question", 1, "private", path.name, str(path), None
            )
            failed: EvalResult = await _run_task(task, agent)
            self.assertIn("verification failed", failed.error or "")
            bad.kill.assert_called_once()
            client.generate.assert_not_awaited()
            result: EvalResult = await _run_task(task, agent)
        self.assertEqual(result.answer, "4")
        unreachable.kill.assert_called_once()
        good.files.write.assert_called_once_with("/home/user/example.xlsx", b"input")
        good.kill.assert_called_once()
        request: ModelRequest = client.generate.await_args.args[0]
        self.assertEqual(
            request.messages[0].content,
            "Question\n\nAttached file in the Python sandbox: /home/user/example.xlsx",
        )
