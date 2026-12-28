"""Behavior of agent runs with direct answers and tool calls."""

import unittest
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from agent_harness.agent import (
    Agent,
    AgentResult,
    OrchestratorAgent,
    ReActAgent,
    SubAgent,
)
from agent_harness.core.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.tools import LocalSandboxSession
from agent_harness.tools.base import Tool, ToolDefinition


class FakeModelClient(ModelClient):
    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        return Ok(
            ModelResponse(
                stop_reason=StopReason.COMPLETED,
                messages=[ModelMessage(content="4")],
            )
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

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        if len(self.requests) == 1:
            return Ok(
                ModelResponse(
                    stop_reason=StopReason.TOOL_CALL,
                    messages=[
                        ToolCall(
                            call_id="call_1", name="add", arguments={"a": 2, "b": 2}
                        )
                    ],
                )
            )
        return Ok(
            ModelResponse(
                stop_reason=StopReason.COMPLETED,
                messages=[ModelMessage(content="4")],
            )
        )


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_turn_reminder_uses_model_turns_not_tool_call_count(
        self,
    ) -> None:
        tool: AddTool = AddTool()
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall("first", "add", {"a": 1, "b": 1}),
                        ToolCall("second", "add", {"a": 2, "b": 2}),
                    ],
                )
            ),
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall("third", "add", {"a": 3, "b": 3}),
                    ],
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("6")])),
        ]
        agent: ReActAgent = ReActAgent(
            "Calculate.", model, [tool], max_iterations=3
        )
        base_instructions: str = agent.instructions

        result: AgentResult = await agent.run("Calculate the sums.")

        requests: list[ModelRequest] = [
            call.args[0] for call in model.generate.await_args_list
        ]
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0].instructions, base_instructions)
        self.assertEqual(requests[1].instructions, base_instructions)
        self.assertIn("This is your final model turn", requests[2].instructions)
        self.assertIn("tools are disabled", requests[2].instructions)
        self.assertIn(
            "Return your best supported final answer", requests[2].instructions
        )
        self.assertTrue(requests[2].instructions.startswith(base_instructions))
        self.assertEqual(
            requests[2].instructions.count("This is your final model turn"), 1
        )
        self.assertEqual(agent.instructions, base_instructions)
        self.assertEqual(requests[2].tools, [tool.definition])
        self.assertEqual(requests[2].tool_choice, "none")
        self.assertEqual(len(tool.calls), 3)
        self.assertEqual(result.result, Ok("6"))

    async def test_single_turn_run_receives_final_reminder_without_tools(self) -> None:
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])
        )
        agent: ReActAgent = ReActAgent("Answer.", model, [], max_iterations=1)

        await agent.run("What is 2 + 2?")
        await agent.run("What is 3 + 1?")

        request: ModelRequest
        for request in [call.args[0] for call in model.generate.await_args_list]:
            self.assertEqual(
                request.instructions.count("This is your final model turn"), 1
            )
            self.assertEqual(request.tools, [])
        self.assertNotIn("This is your final model turn", agent.instructions)

    async def test_run_communicates_model_turn_budget_in_first_request(self) -> None:
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])
        )
        agent: ReActAgent = ReActAgent(
            "Answer the question.", model, [AddTool()], max_iterations=3
        )

        await agent.run("What is 2 + 2?")

        request: ModelRequest = model.generate.await_args.args[0]
        self.assertIn("3 model turns", request.instructions)
        self.assertIn("including your final answer", request.instructions)

    async def test_instructions_and_tools_remain_available_on_every_turn(self) -> None:
        tool: AddTool = AddTool()
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL, [ToolCall("call_1", "add", {"a": 2, "b": 2})]
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])),
        ]
        agent: ReActAgent = ReActAgent(
            "Answer the question.", model, [tool], max_iterations=2
        )

        result: AgentResult = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Ok("4"))
        requests: list[ModelRequest] = [
            call.args[0] for call in model.generate.await_args_list
        ]
        self.assertEqual(requests[0].instructions, agent.instructions)
        self.assertIn("This is your final model turn", requests[1].instructions)
        self.assertIn("tools are disabled", requests[1].instructions)
        request: ModelRequest
        for index, request in enumerate(requests):
            self.assertEqual(request.tools, [tool.definition])
            self.assertEqual(
                request.tool_choice, "none" if index == len(requests) - 1 else "auto"
            )
        self.assertEqual(tool.calls, [{"a": 2, "b": 2}])

    async def test_run_accepts_stop_sequence_answer(self) -> None:
        tool = AddTool()
        answer = ModelMessage(content="4")
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.return_value = Ok(
            ModelResponse(stop_reason=StopReason.STOP_SEQUENCE, messages=[answer])
        )
        agent = ReActAgent("Answer the question.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Ok("4"))
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?"), answer],
        )
        model_client.generate.assert_awaited_once()
        self.assertEqual(tool.calls, [])

    async def test_run_rejects_stop_sequence_without_answer(self) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.return_value = Ok(
            ModelResponse(stop_reason=StopReason.STOP_SEQUENCE, messages=[])
        )
        agent = ReActAgent("Answer the question.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(
            result.result, Err("Stop-sequence response contained no model answer.")
        )
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?")],
        )
        model_client.generate.assert_awaited_once()
        self.assertEqual(tool.calls, [])

    async def test_run_returns_terminal_stop_errors_with_context(self) -> None:
        cases = [
            (StopReason.REFUSAL, "Model refused the request."),
            (
                StopReason.CONTENT_FILTER,
                "Model output was blocked by a content filter.",
            ),
            (StopReason.UNKNOWN, "Unknown model stop reason."),
        ]
        for stop_reason, error in cases:
            with self.subTest(stop_reason=stop_reason):
                tool = AddTool()
                tool_call = ToolCall(
                    call_id="call_1", name="add", arguments={"a": 2, "b": 2}
                )
                model_client = AsyncMock(spec=ModelClient)
                model_client.generate.side_effect = [
                    Ok(
                        ModelResponse(
                            stop_reason=StopReason.TOOL_CALL, messages=[tool_call]
                        )
                    ),
                    Ok(
                        ModelResponse(
                            stop_reason=stop_reason,
                            messages=[
                                ModelMessage(content="Incomplete or refused answer"),
                                ToolCall(
                                    call_id="ignored",
                                    name="add",
                                    arguments={"a": 3, "b": 5},
                                ),
                            ],
                        )
                    ),
                ]
                agent = ReActAgent("Use the add tool.", model_client, [tool])

                result = await agent.run("What is 2 + 2?")

                self.assertEqual(result.result, Err(error))
                self.assertEqual(
                    [event.message for event in result.context.events],
                    [
                        UserMessage(content="What is 2 + 2?"),
                        tool_call,
                        ToolResult(call_id="call_1", outcome=Ok("4")),
                    ],
                )
                self.assertEqual(model_client.generate.await_count, 2)
                self.assertEqual(tool.calls, [{"a": 2, "b": 2}])

    async def test_run_returns_output_limit_error_with_context(self) -> None:
        tool = AddTool()
        tool_call = ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2})
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[tool_call])),
            Ok(
                ModelResponse(
                    stop_reason=StopReason.OUTPUT_LIMIT,
                    messages=[ModelMessage(content="The answer is")],
                )
            ),
        ]
        agent = ReActAgent("Use the add tool to answer.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Err("Model output limit reached."))
        self.assertEqual(
            [event.message for event in result.context.events],
            [
                UserMessage(content="What is 2 + 2?"),
                tool_call,
                ToolResult(call_id="call_1", outcome=Ok("4")),
                ModelMessage(content="The answer is"),
            ],
        )
        self.assertEqual(model_client.generate.await_count, 2)
        self.assertEqual(tool.calls, [{"a": 2, "b": 2}])

    async def test_run_rejects_completed_response_without_answer(self) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.return_value = Ok(
            ModelResponse(stop_reason=StopReason.COMPLETED, messages=[])
        )
        agent = ReActAgent("Answer the question.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        model_client.generate.assert_awaited_once()
        self.assertEqual(
            result.result, Err("Completed response contained no model answer.")
        )
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?")],
        )
        self.assertEqual(tool.calls, [])

    async def test_run_retries_empty_completed_response_when_configured(self) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[])),
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="4")],
                )
            ),
        ]
        agent = ReActAgent(
            "Answer the question.",
            model_client,
            [tool],
            max_iterations=1,
            empty_response_retries=2,
        )

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(model_client.generate.await_count, 2)
        self.assertEqual(result.result, Ok("4"))
        retry_request: ModelRequest = model_client.generate.await_args_list[1].args[0]
        self.assertIn("empty", retry_request.instructions.lower())

    async def test_run_retries_malformed_json_tool_call_error(self) -> None:
        tool: AddTool = AddTool()
        model_client: AsyncMock = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Err("JSONDecodeError: Unterminated string starting at: line 1 column 13"),
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="4")],
                )
            ),
        ]
        agent: ReActAgent = ReActAgent(
            "Answer the question.",
            model_client,
            [tool],
            max_iterations=2,
            empty_response_retries=2,
        )

        result: AgentResult = await agent.run("What is 2 + 2?")

        self.assertEqual(model_client.generate.await_count, 2)
        self.assertEqual(result.result, Ok("4"))
        retry_request: ModelRequest = model_client.generate.await_args_list[1].args[0]
        self.assertIn("malformed JSON", retry_request.instructions)

    async def test_run_retries_final_turn_raw_tool_call_leak(self) -> None:
        tool: AddTool = AddTool()
        model_client: AsyncMock = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="call:think{thought:working}")],
                )
            ),
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="FINAL ANSWER: 4")],
                )
            ),
        ]
        agent: ReActAgent = ReActAgent(
            "Answer the question.",
            model_client,
            [tool],
            max_iterations=1,
            empty_response_retries=2,
        )

        result: AgentResult = await agent.run("What is 2 + 2?")

        self.assertEqual(model_client.generate.await_count, 2)
        self.assertEqual(result.result, Ok("FINAL ANSWER: 4"))
        retry_request: ModelRequest = model_client.generate.await_args_list[1].args[0]
        self.assertIn("raw tool call", retry_request.instructions)
        self.assertIsInstance(retry_request.messages[-1], UserMessage)
        self.assertIn("raw tool call", retry_request.messages[-1].content)
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?"), ModelMessage("FINAL ANSWER: 4")],
        )

    async def test_run_rejects_tool_call_response_without_tool_calls(self) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.return_value = Ok(
            ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[])
        )
        agent = ReActAgent("Use the add tool.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        model_client.generate.assert_awaited_once()
        self.assertEqual(
            result.result, Err("Tool-call response contained no tool calls.")
        )
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?")],
        )
        self.assertEqual(tool.calls, [])

    async def test_run_returns_model_failure_with_context_without_retrying(
        self,
    ) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.return_value = Err("TimeoutError: Request timed out")
        agent = ReActAgent("Answer the question.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Err("TimeoutError: Request timed out"))
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?")],
        )
        model_client.generate.assert_awaited_once()
        self.assertEqual(tool.calls, [])

    async def test_run_preserves_tool_history_when_next_model_request_fails(
        self,
    ) -> None:
        tool = AddTool()
        tool_call = ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2})
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[tool_call])),
            Err("ConnectionError: Model unavailable"),
        ]
        agent = ReActAgent("Use the add tool.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Err("ConnectionError: Model unavailable"))
        history = [
            UserMessage(content="What is 2 + 2?"),
            tool_call,
            ToolResult(call_id="call_1", outcome=Ok("4")),
        ]
        self.assertEqual([event.message for event in result.context.events], history)
        self.assertEqual(tool.calls, [{"a": 2, "b": 2}])
        self.assertEqual(model_client.generate.await_count, 2)
        next_request = model_client.generate.await_args_list[1].args[0]
        self.assertEqual(next_request.messages, history)

    async def test_run_returns_model_answer_and_records_conversation(self) -> None:
        agent = ReActAgent(
            instructions="Answer the question.",
            model_client=FakeModelClient(),
            tools=[],
        )

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Ok("4"))
        self.assertEqual(
            [event.message for event in result.context.events],
            [UserMessage(content="What is 2 + 2?"), ModelMessage(content="4")],
        )

    async def test_run_executes_tool_and_records_result(self) -> None:
        tool = AddTool()
        model_client = ToolCallingModelClient()
        agent = ReActAgent(
            instructions="Use the add tool to answer the question.",
            model_client=model_client,
            tools=[tool],
        )

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(tool.calls, [{"a": 2, "b": 2}])
        self.assertEqual(result.result, Ok("4"))
        expected_history = [
            UserMessage(content="What is 2 + 2?"),
            ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2}),
            ToolResult(call_id="call_1", outcome=Ok("4")),
            ModelMessage(content="4"),
        ]
        self.assertEqual(
            [event.message for event in result.context.events], expected_history
        )
        self.assertEqual(len(model_client.requests), 2)
        self.assertEqual(model_client.requests[0].tools, [tool.definition])
        self.assertEqual(model_client.requests[1].messages, expected_history[:-1])

    async def test_run_sends_tool_execution_failure_to_model(self) -> None:
        tool = AddTool()
        model_client = AsyncMock(spec=ModelClient)
        tool_call = ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2})
        answer = ModelMessage(content="The add tool failed.")
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[tool_call])),
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[answer])),
        ]
        agent = ReActAgent(
            instructions="Use the add tool to answer the question.",
            model_client=model_client,
            tools=[tool],
        )
        error = RuntimeError("Tool execution failed")

        with patch.object(tool, "execute", side_effect=error) as execute:
            result = await agent.run("What is 2 + 2?")

        execute.assert_called_once_with(a=2, b=2)
        expected_history = [
            UserMessage(content="What is 2 + 2?"),
            tool_call,
            ToolResult(
                call_id="call_1",
                outcome=Err("RuntimeError: Tool execution failed"),
            ),
            answer,
        ]
        self.assertEqual(result.result, Ok(answer.content))
        self.assertEqual(
            [event.message for event in result.context.events], expected_history
        )
        self.assertEqual(model_client.generate.await_count, 2)
        next_request = model_client.generate.await_args_list[1].args[0]
        self.assertEqual(next_request.messages, expected_history[:-1])

    async def test_run_continues_remaining_tool_calls_after_failures(self) -> None:
        tool = AddTool()
        tool_calls = [
            ToolCall(call_id="missing", name="unknown", arguments={}),
            ToolCall(call_id="failed", name="add", arguments={"a": 2}),
            ToolCall(call_id="success", name="add", arguments={"a": 3, "b": 5}),
        ]
        model_client = AsyncMock(spec=ModelClient)
        answer = ModelMessage(content="Two calls failed; the last returned 8.")
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=tool_calls)),
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[answer])),
        ]
        agent = ReActAgent(
            instructions="Use the tools and report the results.",
            model_client=model_client,
            tools=[tool],
        )

        result = await agent.run("Run the calculations.")

        expected_history = [
            UserMessage(content="Run the calculations."),
            *tool_calls,
            ToolResult(
                call_id="missing", outcome=Err("ValueError: Unknown tool: unknown")
            ),
            ToolResult(call_id="failed", outcome=Err("KeyError: 'b'")),
            ToolResult(call_id="success", outcome=Ok("8")),
            answer,
        ]
        self.assertEqual(tool.calls, [{"a": 2}, {"a": 3, "b": 5}])
        self.assertEqual(result.result, Ok(answer.content))
        self.assertEqual(
            [event.message for event in result.context.events], expected_history
        )
        self.assertEqual(model_client.generate.await_count, 2)
        next_request = model_client.generate.await_args_list[1].args[0]
        self.assertEqual(next_request.messages, expected_history[:-1])

    async def test_run_executes_multiple_tool_calls_and_records_results(self) -> None:
        tool = AddTool()
        tool_calls = [
            ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2}),
            ToolCall(call_id="call_2", name="add", arguments={"a": 3, "b": 5}),
        ]
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=tool_calls)),
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="4 and 8")],
                )
            ),
        ]
        agent = ReActAgent(
            instructions="Use the add tool for both sums.",
            model_client=model_client,
            tools=[tool],
        )

        result = await agent.run("What are 2 + 2 and 3 + 5?")

        self.assertEqual(tool.calls, [{"a": 2, "b": 2}, {"a": 3, "b": 5}])
        self.assertEqual(result.result, Ok("4 and 8"))
        expected_history = [
            UserMessage(content="What are 2 + 2 and 3 + 5?"),
            *tool_calls,
            ToolResult(call_id="call_1", outcome=Ok("4")),
            ToolResult(call_id="call_2", outcome=Ok("8")),
            ModelMessage(content="4 and 8"),
        ]
        self.assertEqual(
            [event.message for event in result.context.events], expected_history
        )
        self.assertEqual(model_client.generate.await_count, 2)
        next_request = model_client.generate.await_args_list[1].args[0]
        self.assertEqual(next_request.messages, expected_history[:-1])

    async def test_run_retries_tool_with_corrected_arguments_after_failure(
        self,
    ) -> None:
        tool = AddTool()
        failed_call = ToolCall(call_id="failed", name="add", arguments={"a": 2})
        retry = ToolCall(call_id="retry", name="add", arguments={"a": 2, "b": 2})
        answer = ModelMessage(content="4")
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[failed_call])),
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[retry])),
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[answer])),
        ]
        agent = ReActAgent("Correct failed calls and retry.", model_client, [tool])

        result = await agent.run("What is 2 + 2?")

        history = [
            UserMessage(content="What is 2 + 2?"),
            failed_call,
            ToolResult(call_id="failed", outcome=Err("KeyError: 'b'")),
            retry,
            ToolResult(call_id="retry", outcome=Ok("4")),
            answer,
        ]
        self.assertEqual(tool.calls, [{"a": 2}, {"a": 2, "b": 2}])
        self.assertEqual(result.result, Ok("4"))
        self.assertEqual([event.message for event in result.context.events], history)
        self.assertEqual(model_client.generate.await_count, 3)
        requests = [call.args[0] for call in model_client.generate.await_args_list]
        self.assertEqual(requests[1].messages, history[:3])
        self.assertEqual(requests[2].messages, history[:5])

    async def test_run_preserves_history_across_multiple_tool_rounds(self) -> None:
        tool = AddTool()
        first_call = ToolCall(call_id="first", name="add", arguments={"a": 2, "b": 2})
        second_call = ToolCall(call_id="second", name="add", arguments={"a": 4, "b": 3})
        answer = ModelMessage(content="7")
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[first_call])),
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[second_call])),
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[answer])),
        ]
        agent = ReActAgent("Calculate the sum in steps.", model_client, [tool])

        result = await agent.run("What is 2 + 2 + 3?")

        history = [
            UserMessage(content="What is 2 + 2 + 3?"),
            first_call,
            ToolResult(call_id="first", outcome=Ok("4")),
            second_call,
            ToolResult(call_id="second", outcome=Ok("7")),
            answer,
        ]
        self.assertEqual(tool.calls, [{"a": 2, "b": 2}, {"a": 4, "b": 3}])
        self.assertEqual(result.result, Ok("7"))
        self.assertEqual([event.message for event in result.context.events], history)
        self.assertEqual(model_client.generate.await_count, 3)
        requests = [call.args[0] for call in model_client.generate.await_args_list]
        self.assertEqual(requests[0].messages, history[:1])
        self.assertEqual(requests[1].messages, history[:3])
        self.assertEqual(requests[2].messages, history[:5])

    async def test_run_routes_calls_to_different_tools_by_name(self) -> None:
        add = AddTool()
        multiply = Mock(spec=Tool)
        multiply.definition = ToolDefinition(
            name="multiply",
            description="Multiply two integers.",
            parameters=add.definition.parameters,
        )
        multiply.execute.side_effect = lambda **kwargs: str(kwargs["a"] * kwargs["b"])
        tool_calls = [
            ToolCall(call_id="product", name="multiply", arguments={"a": 3, "b": 5}),
            ToolCall(call_id="sum", name="add", arguments={"a": 3, "b": 5}),
        ]
        answer = ModelMessage(content="15 and 8")
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=tool_calls)),
            Ok(ModelResponse(stop_reason=StopReason.COMPLETED, messages=[answer])),
        ]
        agent = ReActAgent(
            "Use both arithmetic tools.", model_client, [add, multiply]
        )

        result = await agent.run("Multiply and add 3 and 5.")

        multiply.execute.assert_called_once_with(a=3, b=5)
        self.assertEqual(add.calls, [{"a": 3, "b": 5}])
        history = [
            UserMessage(content="Multiply and add 3 and 5."),
            *tool_calls,
            ToolResult(call_id="product", outcome=Ok("15")),
            ToolResult(call_id="sum", outcome=Ok("8")),
            answer,
        ]
        self.assertEqual(result.result, Ok(answer.content))
        self.assertEqual([event.message for event in result.context.events], history)
        self.assertEqual(model_client.generate.await_count, 2)
        for call in model_client.generate.await_args_list:
            self.assertEqual(call.args[0].tools, [add.definition, multiply.definition])
        next_request = model_client.generate.await_args_list[1].args[0]
        self.assertEqual(next_request.messages, history[:-1])

    async def test_run_stops_at_iteration_limit_after_repeated_tool_failures(
        self,
    ) -> None:
        tool = AddTool()
        tool_calls = [
            ToolCall(call_id=f"call_{index}", name="add", arguments={"a": 2})
            for index in range(3)
        ]
        model_client = AsyncMock(spec=ModelClient)
        model_client.generate.side_effect = [
            Ok(ModelResponse(stop_reason=StopReason.TOOL_CALL, messages=[tool_call]))
            for tool_call in tool_calls
        ]
        agent = ReActAgent(
            "Retry failed calls.", model_client, [tool], max_iterations=3
        )

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(
            result.result, Err("Max iterations reached without a final result.")
        )
        self.assertEqual(model_client.generate.await_count, 3)
        self.assertEqual(tool.calls, [{"a": 2}] * 3)
        history = [UserMessage(content="What is 2 + 2?")]
        for index, call in enumerate(model_client.generate.await_args_list):
            self.assertEqual(call.args[0].messages, history)
            if index == 2:
                self.assertIn(
                    "This is your final model turn", call.args[0].instructions
                )
            else:
                self.assertEqual(call.args[0].instructions, agent.instructions)
            self.assertEqual(call.args[0].tools, [tool.definition])
            self.assertEqual(call.args[0].tool_choice, "none" if index == 2 else "auto")
            history.extend(
                [
                    tool_calls[index],
                    ToolResult(call_id=f"call_{index}", outcome=Err("KeyError: 'b'")),
                ]
            )
        self.assertEqual([event.message for event in result.context.events], history)

    async def test_run_sends_empty_successful_tool_output_to_model(self) -> None:
        tool = AddTool()
        model_client = ToolCallingModelClient()
        agent = ReActAgent("Use the tool.", model_client, [tool])

        with patch.object(tool, "execute", return_value="") as execute:
            result = await agent.run("What is 2 + 2?")

        execute.assert_called_once_with(a=2, b=2)
        history = [
            UserMessage(content="What is 2 + 2?"),
            ToolCall(call_id="call_1", name="add", arguments={"a": 2, "b": 2}),
            ToolResult(call_id="call_1", outcome=Ok("")),
            ModelMessage(content="4"),
        ]
        self.assertEqual(result.result, Ok("4"))
        self.assertEqual([event.message for event in result.context.events], history)
        self.assertEqual(len(model_client.requests), 2)
        self.assertEqual(model_client.requests[1].messages, history[:-1])


class DelegatorAndWorkerAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_delegator_wires_default_tools_and_preserves_sandbox(
        self,
    ) -> None:
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall(
                            "d1",
                            "delegate_code",
                            {"goal": "Set x = 21 in Python"},
                        )
                    ],
                )
            ),
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [ToolCall("p1", "run_python", {"code": "x = 21\nprint(x)"})],
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("Stored x=21")])),
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall(
                            "d2",
                            "delegate_code",
                            {"goal": "Print x * 2 from Python"},
                        )
                    ],
                )
            ),
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [ToolCall("p2", "run_python", {"code": "print(x * 2)"})],
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("42")])),
            Ok(
                ModelResponse(
                    StopReason.COMPLETED,
                    [ModelMessage("FINAL ANSWER: 42")],
                )
            ),
        ]
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        agent: OrchestratorAgent = OrchestratorAgent(
            model_client=model,
            session=session,
            instructions="Return FINAL ANSWER.",
        )

        self.assertIsInstance(agent, Agent)
        self.assertEqual(
            [tool.definition.name for tool in agent.tools],
            ["todo", "think", "delegate_code"],
        )
        self.assertIn("Persistent Delegator", agent.instructions)
        self.assertIn("Return FINAL ANSWER.", agent.instructions)

        result: AgentResult = await agent.run("Compute 21 * 2 in two delegations.")

        self.assertEqual(result.result, Ok("FINAL ANSWER: 42"))
        # Sandbox should be closed after OrchestratorAgent.run finishes.
        self.assertIsNone(session._worker)

    async def test_code_worker_agent_preserves_shared_sandbox_on_exit(self) -> None:
        model: AsyncMock = AsyncMock(spec=ModelClient)
        model.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("done")])
        )
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        session.run_python("x = 1")
        self.assertIsNotNone(session._worker)
        try:
            worker: SubAgent = SubAgent(
                model_client=model,
                tools=[AddTool()],
            )
            result: AgentResult = await worker.run("Quick check")
            self.assertEqual(result.result, Ok("done"))
            self.assertIsNotNone(session._worker)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
