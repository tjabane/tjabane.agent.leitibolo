"""Exercise B09 routing and trace isolation without external services."""

import json
import os
import re
import unittest
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock, patch

from e2b_code_interpreter import Execution, OutputMessage
from evals.bridge import BridgePythonTool

from agent_harness.agent import AgentResult
from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ModelMessage, ToolCall
from agent_harness.library.result import Ok
from agent_harness.llm import ModelRequest, ModelResponse, StopReason
from agent_harness.tools import E2BSandboxSession
from agent_harness.tools.base import Tool


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_nested_calls_stay_out_of_model_history(self) -> None:
        sandbox: Mock = Mock()
        search: Mock = Mock(spec=Tool)
        search.execute.side_effect = [
            '{"results":[{"url":"hidden"}]}',
            RuntimeError("secret-token"),
        ]
        tool: BridgePythonTool = BridgePythonTool(
            E2BSandboxSession(stateful=True), {"web_search": search}
        )

        def run_code(
            source: str, on_stdout: Callable[[OutputMessage], None], timeout: int
        ) -> Execution:
            self.assertNotIn("secret-token", source)
            marker: str = re.findall(r"WEB_[a-f0-9]{32}", source)[0]
            frames: str = "".join(
                marker + json.dumps(record) + "\n"
                for record in [
                    ["../invalid", "web_search", {"query": "bad"}],
                    ["a" * 32, "run_shell", {}],
                    ["b" * 32, "web_search", {"query": "test"}],
                    ["c" * 32, "web_search", {"query": "hidden"}],
                ]
            )
            execution: Execution = Execution()
            chunk: str
            for chunk in [frames[:10], frames[10:] + "visible"]:
                on_stdout(OutputMessage(chunk, 1, False))
                execution.logs.stdout.append(chunk)
            return execution

        sandbox.run_code.side_effect = run_code
        client: AsyncMock = AsyncMock()
        call: ToolCall = ToolCall("parent", "run_python", {"code": "pass"})
        client.generate.side_effect = [
            Ok(ModelResponse(StopReason.TOOL_CALL, [call])),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("done")])),
        ]
        with (
            patch.dict(os.environ, {"E2B_API_KEY": "secret-token"}),
            patch(
                "agent_harness.tools.sandbox.backends.e2b.Sandbox.create",
                return_value=sandbox,
            ),
        ):
            result: AgentResult = await Agent("test", client, [tool]).run("test")
        self.assertEqual(search.execute.call_count, 2)
        search.execute.assert_any_call(query="test")
        search.execute.assert_any_call(query="hidden")
        self.assertEqual(sandbox.files.write.call_count, 2)
        self.assertNotIn("secret-token", str(sandbox.files.write.call_args_list))
        self.assertNotIn("secret-token", str(result.context.events))
        self.assertEqual(
            [e.parent_call_id for e in result.context.events if e.parent_call_id],
            ["parent"] * 4,
        )
        request: ModelRequest = client.generate.await_args.args[0]
        self.assertEqual([t.name for t in request.tools], ["run_python"])
        self.assertEqual(len(request.messages), 3)
        self.assertNotIn("hidden", str(request.messages))
        self.assertIn("visible", str(request.messages))
