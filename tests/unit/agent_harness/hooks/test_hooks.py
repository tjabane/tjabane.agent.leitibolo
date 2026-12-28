"""Tests for AgentHook onion ordering, transforms, and tool short-circuiting."""

from dataclasses import replace
from unittest import IsolatedAsyncioTestCase

from agent_harness.agent import AgentResult, ReActAgent
from agent_harness.core.messages import ModelMessage, ToolCall, ToolResult
from agent_harness.hooks import AgentHook, HookContext
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.tools.base import Tool, ToolDefinition


class _AddTool(Tool):
    """Simple test tool that records executions and sums two integers."""

    def __init__(self) -> None:
        self.calls: list[dict[str, int]] = []

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="add",
            description="Add two integers.",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        )

    def execute(self, a: int, b: int) -> str:
        self.calls.append({"a": a, "b": b})
        return str(a + b)


class _QueuedModelClient(ModelClient):
    """Fake model client returning queued responses and recording requests."""

    def __init__(self, responses: list[Result[ModelResponse, str]]) -> None:
        self._responses: list[Result[ModelResponse, str]] = list(responses)
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        return self._responses.pop(0)


class _RecordingHook(AgentHook):
    """Hook that logs every lifecycle event with its name."""

    def __init__(self, name: str, trace: list[str]) -> None:
        self._name: str = name
        self._trace: list[str] = trace

    async def before_run(self, hook_context: HookContext) -> None:
        hook_context.state[f"{self._name}_started"] = True
        self._trace.append(f"{self._name}:before_run")

    async def before_model(
        self,
        hook_context: HookContext,
        request: ModelRequest,
    ) -> ModelRequest | None:
        del hook_context, request
        self._trace.append(f"{self._name}:before_model")
        return None

    async def after_model(
        self,
        hook_context: HookContext,
        result: Result[ModelResponse, str],
    ) -> Result[ModelResponse, str] | None:
        del hook_context, result
        self._trace.append(f"{self._name}:after_model")
        return None

    async def before_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
    ) -> ToolCall | ToolResult | None:
        del hook_context, tool_call
        self._trace.append(f"{self._name}:before_tool_call")
        return None

    async def after_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
        tool_result: ToolResult,
    ) -> ToolResult | None:
        del hook_context, tool_call, tool_result
        self._trace.append(f"{self._name}:after_tool_call")
        return None

    async def after_run(
        self,
        hook_context: HookContext,
        result: AgentResult,
    ) -> None:
        del result
        assert hook_context.state.get(f"{self._name}_started") is True
        self._trace.append(f"{self._name}:after_run")


class _TransformHook(AgentHook):
    """Hook that transforms model requests, model responses, tool args, and outputs."""

    async def before_model(
        self,
        hook_context: HookContext,
        request: ModelRequest,
    ) -> ModelRequest | None:
        del hook_context
        return replace(
            request,
            instructions=f"{request.instructions}\n\n[MEMORY] User likes concise math.",
        )

    async def after_model(
        self,
        hook_context: HookContext,
        result: Result[ModelResponse, str],
    ) -> Result[ModelResponse, str] | None:
        del hook_context
        if isinstance(result, Ok) and result.value.stop_reason == StopReason.COMPLETED:
            messages: list[ModelMessage] = [
                ModelMessage(content=f"{msg.content} [checked]")
                for msg in result.value.messages
                if isinstance(msg, ModelMessage)
            ]
            return Ok(
                value=ModelResponse(
                    messages=messages,
                    stop_reason=result.value.stop_reason,
                )
            )
        return None

    async def before_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
    ) -> ToolCall | ToolResult | None:
        del hook_context
        return ToolCall(
            call_id=tool_call.call_id,
            name=tool_call.name,
            arguments={
                "a": tool_call.arguments["a"] * 10,
                "b": tool_call.arguments["b"],
            },
        )

    async def after_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
        tool_result: ToolResult,
    ) -> ToolResult | None:
        del hook_context, tool_call
        if isinstance(tool_result.outcome, Ok):
            return ToolResult(
                call_id=tool_result.call_id,
                outcome=Ok(value=f"result={tool_result.outcome.value}"),
            )
        return None


class _BlockToolHook(AgentHook):
    """Hook that short-circuits tool execution with a blocked ToolResult."""

    async def before_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
    ) -> ToolCall | ToolResult | None:
        del hook_context
        return ToolResult(
            call_id=tool_call.call_id,
            outcome=Err(error="Blocked by policy"),
        )


class AgentHooksTests(IsolatedAsyncioTestCase):
    """Verify hook ordering, transforms, and tool blocking inside ReActAgent."""

    async def test_onion_ordering_across_two_hooks(self) -> None:
        trace: list[str] = []
        tool: _AddTool = _AddTool()
        client: _QueuedModelClient = _QueuedModelClient(
            responses=[
                Ok(
                    value=ModelResponse(
                        messages=[
                            ToolCall(
                                call_id="c1", name="add", arguments={"a": 2, "b": 3}
                            )
                        ],
                        stop_reason=StopReason.TOOL_CALL,
                    )
                ),
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="5")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
            ]
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[tool],
            hooks=[
                _RecordingHook("outer", trace),
                _RecordingHook("inner", trace),
            ],
        )

        result: AgentResult = await agent.run("add 2 and 3")
        self.assertEqual(result.result, Ok(value="5"))
        self.assertEqual(
            trace,
            [
                "outer:before_run",
                "inner:before_run",
                "outer:before_model",
                "inner:before_model",
                "inner:after_model",
                "outer:after_model",
                "outer:before_tool_call",
                "inner:before_tool_call",
                "inner:after_tool_call",
                "outer:after_tool_call",
                "outer:before_model",
                "inner:before_model",
                "inner:after_model",
                "outer:after_model",
                "inner:after_run",
                "outer:after_run",
            ],
        )

    async def test_hooks_transform_requests_responses_and_tool_calls(self) -> None:
        tool: _AddTool = _AddTool()
        client: _QueuedModelClient = _QueuedModelClient(
            responses=[
                Ok(
                    value=ModelResponse(
                        messages=[
                            ToolCall(
                                call_id="c1", name="add", arguments={"a": 2, "b": 3}
                            )
                        ],
                        stop_reason=StopReason.TOOL_CALL,
                    )
                ),
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="23")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
            ]
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[tool],
            hooks=[_TransformHook()],
        )

        result: AgentResult = await agent.run("add 2 and 3")
        self.assertEqual(result.result, Ok(value="23 [checked]"))
        self.assertIn("[MEMORY]", client.requests[0].instructions)
        self.assertEqual(tool.calls, [{"a": 20, "b": 3}])
        tool_result_msg: object = client.requests[1].messages[-1]
        self.assertIsInstance(tool_result_msg, ToolResult)
        assert isinstance(tool_result_msg, ToolResult)
        self.assertEqual(tool_result_msg.outcome, Ok(value="result=23"))

    async def test_before_tool_call_can_short_circuit_tool_execution(self) -> None:
        tool: _AddTool = _AddTool()
        client: _QueuedModelClient = _QueuedModelClient(
            responses=[
                Ok(
                    value=ModelResponse(
                        messages=[
                            ToolCall(
                                call_id="c1", name="add", arguments={"a": 2, "b": 3}
                            )
                        ],
                        stop_reason=StopReason.TOOL_CALL,
                    )
                ),
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="Tool was blocked.")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
            ]
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[tool],
            hooks=[_BlockToolHook()],
        )

        result: AgentResult = await agent.run("add 2 and 3")
        self.assertEqual(result.result, Ok(value="Tool was blocked."))
        self.assertEqual(tool.calls, [])
        tool_result_msg: object = client.requests[1].messages[-1]
        self.assertIsInstance(tool_result_msg, ToolResult)
        assert isinstance(tool_result_msg, ToolResult)
        self.assertEqual(tool_result_msg.outcome, Err(error="Blocked by policy"))
