"""Hosted inference translation and retries without network calls."""

import asyncio
import json
import unittest
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from huggingface_hub import AsyncInferenceClient, ChatCompletionOutput
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import (
    ModelMessage,
    ToolCall,
    ToolResult,
    UserMessage,
)
from agent_harness.library.result import Err, Ok
from agent_harness.llm import (
    HuggingFaceModelClient,
    ImageRequest,
    ModelRequest,
    ModelResponse,
    ReasoningEffort,
    StopReason,
)
from agent_harness.tools.base import Tool, ToolDefinition


def completion(
    reason: str = "stop", content: str | None = "4", calls: list | None = None
) -> ChatCompletionOutput:
    return ChatCompletionOutput.parse_obj_as_instance(
        {
            "id": "response_1",
            "created": 0,
            "model": "test/model",
            "system_fingerprint": "test",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": calls,
                    },
                }
            ],
        }
    )


def tool_call(call_id: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "add", "arguments": arguments},
    }


class HuggingFaceModelClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_read_image_sends_image_and_returns_description(self) -> None:
        request: ImageRequest = ImageRequest(
            b"image bytes", "image/jpeg", "Describe the chart."
        )
        result: Ok[str] | Err[str] = await self.client.read_image(request)
        self.assertEqual(result, Ok("4"))
        options: dict[str, Any] = self.sdk.chat_completion.call_args.kwargs
        self.assertEqual(len(options["messages"]), 1)
        self.assertEqual(
            options["messages"][-1],
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the chart."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,aW1hZ2UgYnl0ZXM="},
                    },
                ],
            },
        )
        self.assertEqual(options["tool_choice"], "none")
        self.assertIsNone(options["tools"])

    async def test_read_image_rejects_empty_or_incomplete_responses(self) -> None:
        response: ChatCompletionOutput
        for response in (
            completion(content=None),
            completion(content=" "),
            completion(reason="length", content="partial"),
            completion(reason="refusal"),
        ):
            with self.subTest(response=response):
                self.sdk.chat_completion.return_value = response
                result: Ok[str] | Err[str] = await self.client.read_image(
                    ImageRequest(b"x")
                )
                self.assertIsInstance(result, Err)

    async def test_read_image_reuses_retries_and_preserves_cancellation(self) -> None:
        self.sdk.chat_completion.side_effect = [OSError("temporary"), completion()]
        sleep: AsyncMock
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep",
            new_callable=AsyncMock,
        ) as sleep:
            result: Ok[str] | Err[str] = await self.client.read_image(
                ImageRequest(b"x")
            )
            self.assertEqual(result, Ok("4"))
            sleep.assert_awaited_once()
        self.assertEqual(self.sdk.chat_completion.await_count, 2)
        self.sdk.chat_completion.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.client.read_image(ImageRequest(b"x"))

    def setUp(self) -> None:
        sdk_patch = patch(
            "agent_harness.llm.clients.hugging_face_client.AsyncInferenceClient"
        )
        self.constructor = sdk_patch.start()
        self.addCleanup(sdk_patch.stop)
        self.sdk = AsyncMock(spec=AsyncInferenceClient)
        self.constructor.return_value = self.sdk
        self.sdk.chat_completion.return_value = completion()
        self.client = HuggingFaceModelClient("test/model", token="test-token")
        self.request = ModelRequest(
            instructions="Answer the question.",
            messages=[UserMessage(content="What is 2 + 2?")],
        )

    async def test_effort_preserves_tool_choice_and_limits(self) -> None:
        client: HuggingFaceModelClient = HuggingFaceModelClient(
            "test/model", reasoning_effort=ReasoningEffort.HIGH
        )
        self.request.tool_choice = "none"
        await client.generate(self.request)
        options: dict[str, Any] = self.sdk.chat_completion.await_args.kwargs
        self.assertEqual(options["extra_body"], {"reasoning_effort": "high"})
        self.assertEqual(options["tool_choice"], "none")
        self.assertEqual(options["max_tokens"], 2048)

    async def test_generate_translates_request_and_successful_response(self) -> None:
        result = await self.client.generate(self.request)

        self.assertEqual(
            result,
            Ok(
                ModelResponse(
                    stop_reason=StopReason.COMPLETED,
                    messages=[ModelMessage(content="4")],
                )
            ),
        )
        self.constructor.assert_called_once_with(
            model="test/model", token="test-token", provider="auto", timeout=60
        )
        self.sdk.chat_completion.assert_awaited_once_with(
            messages=[
                {"role": "system", "content": "Answer the question."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
            tools=None,
            max_tokens=2048,
        )

    async def test_output_limit_preserves_partial_response_and_token_usage(
        self,
    ) -> None:
        response = completion("length", "The answer is")
        response.usage.prompt_tokens = 100
        response.usage.completion_tokens = 2048
        response.usage.total_tokens = 2148
        self.sdk.chat_completion.return_value = response

        result = await self.client.generate(self.request)

        self.assertIsInstance(result, Ok)
        self.assertEqual(result.value.stop_reason, StopReason.OUTPUT_LIMIT)
        self.assertEqual(result.value.messages, [ModelMessage("The answer is")])
        self.assertEqual(
            result.value.usage,
            {
                "prompt_tokens": 100,
                "completion_tokens": 2048,
                "total_tokens": 2148,
            },
        )
        self.sdk.chat_completion.assert_awaited_once()

    async def test_generate_serializes_tool_history_and_definitions(self) -> None:
        definition = ToolDefinition("add", "Add numbers.", {"type": "object"})
        self.request.tools = [definition]
        self.request.messages.extend(
            [
                ModelMessage(content="I will calculate both sums."),
                ToolCall("first", "add", {"a": 2, "b": 2}),
                ToolCall("second", "add", {"a": 3}),
                ToolResult("first", Ok("4")),
                ToolResult("second", Err("KeyError: 'b'")),
            ]
        )
        original_messages = list(self.request.messages)

        await self.client.generate(self.request)

        kwargs = self.sdk.chat_completion.await_args.kwargs
        self.assertEqual(
            kwargs["tools"],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add numbers.",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
        messages = kwargs["messages"]
        self.assertEqual(len(messages), 5)
        self.assertEqual(
            messages[2],
            {
                "role": "assistant",
                "content": "I will calculate both sums.",
                "tool_calls": [
                    tool_call("first", json.dumps({"a": 2, "b": 2})),
                    tool_call("second", json.dumps({"a": 3})),
                ],
            },
        )
        self.assertEqual(
            messages[3], {"role": "tool", "tool_call_id": "first", "content": "4"}
        )
        self.assertEqual(
            messages[4],
            {
                "role": "tool",
                "tool_call_id": "second",
                "content": json.dumps({"error": "KeyError: 'b'"}),
            },
        )
        self.assertEqual(self.request.messages, original_messages)

    async def test_generate_decodes_multiple_tool_calls(self) -> None:
        self.sdk.chat_completion.return_value = completion(
            "tool_calls",
            None,
            [
                tool_call("first", '{"a": 2, "b": 2}'),
                tool_call("second", '{"a": 3, "b": 5}'),
            ],
        )

        result = await self.client.generate(self.request)

        self.assertEqual(
            result,
            Ok(
                ModelResponse(
                    stop_reason=StopReason.TOOL_CALL,
                    messages=[
                        ToolCall("first", "add", {"a": 2, "b": 2}),
                        ToolCall("second", "add", {"a": 3, "b": 5}),
                    ],
                )
            ),
        )

    async def test_generate_decodes_tool_calls_returned_with_stop_reason(self) -> None:
        self.sdk.chat_completion.return_value = completion(
            "stop",
            None,
            [tool_call("first", '{"a": 2, "b": 2}')],
        )

        result = await self.client.generate(self.request)

        self.assertEqual(
            result,
            Ok(
                ModelResponse(
                    stop_reason=StopReason.TOOL_CALL,
                    messages=[ToolCall("first", "add", {"a": 2, "b": 2})],
                )
            ),
        )

    async def test_generate_normalizes_stop_reasons(self) -> None:
        cases = {
            "stop": StopReason.COMPLETED,
            "length": StopReason.OUTPUT_LIMIT,
            "stop_sequence": StopReason.STOP_SEQUENCE,
            "refusal": StopReason.REFUSAL,
            "content_filter": StopReason.CONTENT_FILTER,
            "unexpected": StopReason.UNKNOWN,
        }
        for reason, expected in cases.items():
            with self.subTest(reason=reason):
                self.sdk.chat_completion.return_value = completion(reason)
                result = await self.client.generate(self.request)
                self.assertIsInstance(result, Ok)
                self.assertEqual(result.value.stop_reason, expected)

    async def test_output_limit_does_not_decode_incomplete_tool_arguments(self) -> None:
        self.sdk.chat_completion.return_value = completion(
            "length", None, [tool_call("incomplete", '{"a":')]
        )

        result = await self.client.generate(self.request)

        self.assertEqual(
            result,
            Ok(
                ModelResponse(
                    stop_reason=StopReason.OUTPUT_LIMIT,
                )
            ),
        )

    async def test_final_answer_request_explicitly_disables_tools(self) -> None:
        self.request.tools = [ToolDefinition("add", "Add numbers.", {"type": "object"})]
        self.request.tool_choice = "none"

        result = await self.client.generate(self.request)

        self.assertIsInstance(result, Ok)
        self.assertEqual(
            self.sdk.chat_completion.await_args.kwargs["tool_choice"], "none"
        )
        self.assertIsNone(self.sdk.chat_completion.await_args.kwargs["tools"])

    async def test_malformed_tool_arguments_return_error_without_retry(self) -> None:
        for arguments in ('{"a":', "[1, 2]", '"text"', "null"):
            with self.subTest(arguments=arguments):
                self.sdk.chat_completion.reset_mock()
                self.sdk.chat_completion.return_value = completion(
                    "tool_calls", None, [tool_call("bad", arguments)]
                )
                result = await self.client.generate(self.request)
                self.assertIsInstance(result, Err)
                self.sdk.chat_completion.assert_awaited_once()

    async def test_empty_choices_return_error_without_retry(self) -> None:
        response = completion()
        response.choices = []
        self.sdk.chat_completion.return_value = response

        result = await self.client.generate(self.request)

        self.assertEqual(
            result, Err("ValueError: Hugging Face response contained no choices.")
        )
        self.sdk.chat_completion.assert_awaited_once()

    async def test_temporary_failure_retries_same_request_then_succeeds(self) -> None:
        self.sdk.chat_completion.side_effect = [TimeoutError("Timed out"), completion()]
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            result = await self.client.generate(self.request)

        self.assertIsInstance(result, Ok)
        self.assertEqual(self.sdk.chat_completion.await_count, 2)
        self.assertEqual(
            self.sdk.chat_completion.await_args_list[0],
            self.sdk.chat_completion.await_args_list[1],
        )
        sleep.assert_awaited_once()

    async def test_retry_exhaustion_returns_error(self) -> None:
        self.sdk.chat_completion.side_effect = TimeoutError("Timed out")
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            result = await self.client.generate(self.request)

        self.assertEqual(result, Err("TimeoutError: Timed out"))
        self.assertEqual(self.sdk.chat_completion.await_count, 3)
        self.assertEqual(sleep.await_count, 2)

    async def test_http_failures_retry_only_temporary_statuses(self) -> None:
        for status in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                self.sdk.chat_completion.reset_mock()
                response = Mock(status_code=status, headers={"Retry-After": "2"})
                self.sdk.chat_completion.side_effect = HfHubHTTPError(
                    "Request failed", response=response
                )
                with patch(
                    "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
                ) as sleep:
                    result = await self.client.generate(self.request)
                self.assertIsInstance(result, Err)
                if status in (408, 429, 500, 502, 503, 504):
                    self.assertEqual(self.sdk.chat_completion.await_count, 3)
                    self.assertEqual(sleep.await_count, 2)
                    sleep.assert_awaited_with(2)
                else:
                    self.sdk.chat_completion.assert_awaited_once()
                    sleep.assert_not_awaited()

    async def test_cancellation_propagates_without_retry(self) -> None:
        self.sdk.chat_completion.side_effect = asyncio.CancelledError()
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            with self.assertRaises(asyncio.CancelledError):
                await self.client.generate(self.request)
        self.sdk.chat_completion.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_missing_credentials_fail_without_retry(self) -> None:
        self.sdk.chat_completion.side_effect = LocalTokenNotFoundError("Token required")
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            result = await self.client.generate(self.request)
        self.assertEqual(result, Err("LocalTokenNotFoundError: Token required"))
        self.sdk.chat_completion.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_server_delay_above_limit_returns_error_without_early_retry(
        self,
    ) -> None:
        response = Mock(status_code=429, headers={"Retry-After": "120"})
        self.sdk.chat_completion.side_effect = HfHubHTTPError(
            "Rate limited", response=response
        )
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            result = await self.client.generate(self.request)
        self.assertIsInstance(result, Err)
        self.sdk.chat_completion.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_retry_after_http_date_is_respected(self) -> None:
        retry_date = format_datetime(datetime.now(UTC) + timedelta(seconds=20))
        response = Mock(status_code=503, headers={"Retry-After": retry_date})
        self.sdk.chat_completion.side_effect = [
            HfHubHTTPError("Unavailable", response=response),
            completion(),
        ]
        with patch(
            "agent_harness.llm.clients.hugging_face_client.asyncio.sleep"
        ) as sleep:
            result = await self.client.generate(self.request)
        self.assertIsInstance(result, Ok)
        sleep.assert_awaited_once()
        delay = sleep.await_args.args[0]
        self.assertGreater(delay, 15)
        self.assertLessEqual(delay, 20)

    async def test_context_manager_closes_sdk_even_on_failure(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Failed"):
            async with self.client:
                raise RuntimeError("Failed")
        self.sdk.close.assert_awaited_once()

    async def test_agent_tool_round_trip_uses_hosted_client(self) -> None:
        tool = Mock(spec=Tool)
        tool.definition = ToolDefinition("add", "Add numbers.", {"type": "object"})
        tool.execute.return_value = "4"
        self.sdk.chat_completion.side_effect = [
            completion("tool_calls", None, [tool_call("first", '{"a": 2, "b": 2}')]),
            completion(),
        ]
        agent = Agent("Use the add tool.", self.client, [tool])

        result = await agent.run("What is 2 + 2?")

        self.assertEqual(result.result, Ok("4"))
        tool.execute.assert_called_once_with(a=2, b=2)
        messages = self.sdk.chat_completion.await_args_list[1].kwargs["messages"]
        self.assertEqual(
            messages[-1], {"role": "tool", "tool_call_id": "first", "content": "4"}
        )


if __name__ == "__main__":
    unittest.main()
