"""Behavior of agent runs with direct answers and tool calls."""

import unittest
from typing import Any

from agent_harness.agent.agent import Agent
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason


class FakeModelClient(ModelClient):
    async def generate(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            stop_reason=StopReason.COMPLETED,
            messages=[ModelMessage(content="4")],
        )


class AddTool(Tool):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="add",
            description="Add two integers.",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        )

    def execute(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return str(kwargs["a"] + kwargs["b"])


class ToolCallingModelClient(ModelClient):
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if len(self.requests) == 1:
            return ModelResponse(
                stop_reason=StopReason.TOOL_CALL,
                messages=[
                    ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2})
                ],
            )
        return ModelResponse(
            stop_reason=StopReason.COMPLETED,
            messages=[ModelMessage(content="4")],
        )


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_returns_model_answer_and_records_conversation(self) -> None:
        agent = Agent(
            instructions="Answer the question.",
            model_client=FakeModelClient(),
            tools=[],
        )

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, "4")
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?"), ModelMessage(content="4")],
        )

    async def test_run_executes_tool_and_records_result(self) -> None:
        tool = AddTool()
        model_client = ToolCallingModelClient()
        agent = Agent(
            instructions="Use the add tool to answer the question.",
            model_client=model_client,
            tools=[tool],
        )

        result = await agent.run(query="What is 2 + 2?")

        self.assertEqual(tool.calls, [{"a": 2, "b": 2}])
        self.assertEqual(result.result, "4")
        expected_history = [
            UserMessage(content="What is 2 + 2?"),
            ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2}),
            ToolResult(call_id="call_1", content="4"),
            ModelMessage(content="4"),
        ]
        self.assertEqual(
            [event.message for event in result.context.events], expected_history
        )
        self.assertEqual(len(model_client.requests), 2)
        self.assertEqual(model_client.requests[0].tools, [tool.definition])
        self.assertEqual(model_client.requests[1].messages, expected_history[:-1])


if __name__ == "__main__":
    unittest.main()
