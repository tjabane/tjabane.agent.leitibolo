"""Test ephemeral subagent delegation, context isolation, and nested tracing."""

import unittest
from typing import Any

from agent_harness.agent import AgentResult, DelegateTool
from agent_harness.agent import DelegateTool
from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.context import Event
from agent_harness.core.messages import (
    ModelMessage,
    ToolCall,
    ToolResult,
    UserMessage,
)
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.tools.base import Tool, ToolDefinition


class _EchoTool(Tool):
    """Deterministic worker tool returning noisy output."""

    def __init__(self, output: str = "NOISY_RAW_HTML_AND_TRACEBACK") -> None:
        self._output: str = output
        self.calls: list[dict[str, Any]] = []

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="echo",
            description="Echo text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        )

    def execute(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return self._output


class _ScriptedClient(ModelClient):
    """Return a scripted sequence of responses and record every request."""

    def __init__(self, responses: list[Result[ModelResponse, str]]) -> None:
        self._responses: list[Result[ModelResponse, str]] = list(responses)
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("No scripted response remaining.")
        return self._responses.pop(0)


class DelegateToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify EPSS context isolation, nested trace events, and error handling."""

    async def test_delegation_isolates_parent_context_and_records_nested_events(
        self,
    ) -> None:
        """Keep worker tool noise out of parent requests while preserving traces."""
        worker_tool: _EchoTool = _EchoTool("RAW_NOISE_999")
        worker_client: _ScriptedClient = _ScriptedClient(
            [
                Ok(
                    ModelResponse(
                        StopReason.TOOL_CALL,
                        [ToolCall("w-1", "echo", {"text": "probe"})],
                    )
                ),
                Ok(
                    ModelResponse(
                        StopReason.COMPLETED,
                        [ModelMessage("Clean verified result: 42")],
                    )
                ),
            ]
        )
        delegate: DelegateTool = DelegateTool(
            worker_client, [worker_tool], max_iterations=4
        )
        parent_client: _ScriptedClient = _ScriptedClient(
            [
                Ok(
                    ModelResponse(
                        StopReason.TOOL_CALL,
                        [
                            ToolCall(
                                "p-1",
                                "delegate_code",
                                {"goal": "Compute value", "context": "x = 21"},
                            )
                        ],
                    )
                ),
                Ok(
                    ModelResponse(
                        StopReason.COMPLETED,
                        [ModelMessage("FINAL ANSWER: 42")],
                    )
                ),
            ]
        )
        parent: Agent = Agent("Delegate work.", parent_client, [delegate])
        result: AgentResult = await parent.run("What is 2x?")

        self.assertEqual(result.result, Ok("FINAL ANSWER: 42"))
        self.assertEqual(worker_tool.calls, [{"text": "probe"}])

        # Parent's second request must NOT contain worker's internal tool noise.
        second_parent_req: ModelRequest = parent_client.requests[1]
        serialized: str = repr(second_parent_req.messages)
        self.assertIn("Clean verified result: 42", serialized)
        self.assertNotIn("RAW_NOISE_999", serialized)
        self.assertNotIn("w-1", serialized)

        # Worker events are preserved in parent context under parent_call_id="p-1".
        nested: list[Event] = [
            ev for ev in result.context.events if ev.parent_call_id == "p-1"
        ]
        self.assertTrue(
            any(
                isinstance(ev.message, ToolResult)
                and ev.message.outcome == Ok("RAW_NOISE_999")
                for ev in nested
            )
        )
        # Worker received both goal and context in its initial UserMessage.
        first_worker_msg: Any = worker_client.requests[0].messages[0]
        self.assertIsInstance(first_worker_msg, UserMessage)
        self.assertIn("Compute value", first_worker_msg.content)
        self.assertIn("x = 21", first_worker_msg.content)

    async def test_consecutive_delegations_use_ephemeral_contexts(self) -> None:
        """Each delegate_code call starts with a fresh worker history."""
        worker_client: _ScriptedClient = _ScriptedClient(
            [
                Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("First done")])),
                Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("Second done")])),
            ]
        )
        delegate: DelegateTool = DelegateTool(
            worker_client, [_EchoTool()], max_iterations=3
        )
        first: str = await delegate.execute(goal="Step 1")
        second: str = await delegate.execute(goal="Step 2")
        self.assertEqual(first, "First done")
        self.assertEqual(second, "Second done")
        self.assertEqual(len(worker_client.requests[1].messages), 1)
        self.assertNotIn("First done", repr(worker_client.requests[1].messages))

    async def test_worker_turn_limit_surfaces_as_tool_error(self) -> None:
        """Report worker failure as RuntimeError when turn budget is exhausted."""
        worker_client: _ScriptedClient = _ScriptedClient(
            [
                Ok(
                    ModelResponse(
                        StopReason.TOOL_CALL,
                        [ToolCall("w-1", "echo", {"text": "loop"})],
                    )
                ),
                Ok(
                    ModelResponse(
                        StopReason.TOOL_CALL,
                        [ToolCall("w-2", "echo", {"text": "loop"})],
                    )
                ),
            ]
        )
        delegate: DelegateTool = DelegateTool(
            worker_client, [_EchoTool()], max_iterations=2
        )
        with self.assertRaisesRegex(RuntimeError, "Max iterations reached"):
            await delegate.execute(goal="Loop forever")

        err_client: _ScriptedClient = _ScriptedClient([Err("Provider down")])
        err_delegate: DelegateTool = DelegateTool(
            err_client, [_EchoTool()], max_iterations=2
        )
        with self.assertRaisesRegex(RuntimeError, "Provider down"):
            await err_delegate.execute(goal="Fail immediately")

    async def test_validation_rejects_nested_delegate_and_bad_arguments(self) -> None:
        """Enforce constructor constraints and execute argument validation."""
        client: _ScriptedClient = _ScriptedClient([])
        inner: DelegateTool = DelegateTool(client, [_EchoTool()])
        with self.assertRaisesRegex(ValueError, "Nested DelegateTool"):
            DelegateTool(client, [inner])
        with self.assertRaises(ValueError):
            DelegateTool(client, [])
        with self.assertRaises(ValueError):
            DelegateTool(client, [_EchoTool()], max_iterations=0)
        with self.assertRaises(ValueError):
            DelegateTool(client, [_EchoTool()], name=" ")

        with self.assertRaises(TypeError):
            await inner.execute()
        with self.assertRaises(TypeError):
            await inner.execute(goal="ok", extra=True)
        with self.assertRaises(ValueError):
            await inner.execute(goal="   ")
        with self.assertRaises(ValueError):
            await inner.execute(goal="ok", context="  ")
