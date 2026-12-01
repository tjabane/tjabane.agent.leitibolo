"""Exercise OpenAI translation and failures without network requests."""

import asyncio
import json
import os
import unittest
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from openai.types.chat import ChatCompletion

from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.agent.tool import ToolDefinition
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelRequest, ModelResponse, OpenAIModelClient, StopReason


def completion(
    reason: str = "stop",
    content: str | None = "4",
    *,
    calls: list[dict[str, Any]] | None = None,
    refusal: str | None = None,
) -> ChatCompletion:
    """Build an SDK response for offline tests.

    Args:
        reason: API finish reason.
        content: Assistant text.
        calls: Function calls.
        refusal: Refusal text.

    Returns:
        A validated SDK chat completion.
    """
    return ChatCompletion.model_validate(
        {
            "id": "response-1",
            "created": 0,
            "model": "gpt-5",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": reason,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": calls,
                        "refusal": refusal,
                    },
                }
            ],
        }
    )


class OpenAIModelClientTests(unittest.IsolatedAsyncioTestCase):
    """Test request options, response boundaries, and resource cleanup."""

    def setUp(self) -> None:
        sdk_patch: Any = patch("agent_harness.llm.clients.openai_client.AsyncOpenAI")
        self.constructor: Mock = sdk_patch.start()
        self.addCleanup(sdk_patch.stop)
        self.sdk: AsyncMock = AsyncMock()
        self.constructor.return_value = self.sdk
        self.sdk.chat.completions.create.return_value = completion()
        self.client: OpenAIModelClient = OpenAIModelClient(token="test-key")

    async def test_gpt5_request_and_structured_verdict(self) -> None:
        schema: dict[str, Any] = {"type": "object", "properties": {}}
        request: ModelRequest = ModelRequest(
            "Verify.",
            [UserMessage("Candidate")],
            tool_choice="none",
            response_schema=schema,
        )
        result: Result[ModelResponse, str] = await self.client.generate(request)
        self.assertEqual(
            result, Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")]))
        )
        self.constructor.assert_called_once_with(
            api_key="test-key", timeout=120, max_retries=2
        )
        self.sdk.chat.completions.create.assert_awaited_once_with(
            model="gpt-5",
            messages=[
                {"role": "developer", "content": "Verify."},
                {"role": "user", "content": "Candidate"},
            ],
            max_completion_tokens=8192,
            store=False,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

    async def test_tool_history_groups_calls_and_serializes_errors(self) -> None:
        request: ModelRequest = ModelRequest(
            "Calculate.",
            [
                UserMessage("Add"),
                ModelMessage("Calculating"),
                ToolCall("one", "add", {"a": 1}),
                ToolCall("two", "add", {"a": 2}),
                ToolResult("one", Ok("2")),
                ToolResult("two", Err("failed")),
            ],
            tools=[ToolDefinition("add", "Add", {"type": "object"})],
        )
        await self.client.generate(request)
        options: dict[str, Any] = self.sdk.chat.completions.create.await_args.kwargs
        self.assertEqual(len(options["messages"][2]["tool_calls"]), 2)
        self.assertEqual(options["messages"][2]["content"], "Calculating")
        self.assertEqual(options["messages"][-2]["tool_call_id"], "one")
        self.assertEqual(
            json.loads(options["messages"][-1]["content"]), {"error": "failed"}
        )
        self.assertEqual(options["tools"][0]["function"]["name"], "add")
        self.assertEqual(options["tool_choice"], "auto")
        self.assertNotIn("response_format", options)
        request.tool_choice = "none"
        await self.client.generate(request)
        self.assertEqual(
            self.sdk.chat.completions.create.await_args.kwargs["tool_choice"], "none"
        )

    async def test_function_call_response_is_normalized(self) -> None:
        self.sdk.chat.completions.create.return_value = completion(
            "tool_calls",
            None,
            calls=[
                {
                    "id": "one",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a": 1}'},
                }
            ],
        )
        self.assertEqual(
            await self.client.generate(ModelRequest("")),
            Ok(ModelResponse(StopReason.TOOL_CALL, [ToolCall("one", "add", {"a": 1})])),
        )

    async def test_truncation_filter_and_refusal_are_not_completed(self) -> None:
        finish: str
        expected: StopReason
        for finish, expected in (
            ("length", StopReason.OUTPUT_LIMIT),
            ("content_filter", StopReason.CONTENT_FILTER),
        ):
            with self.subTest(finish=finish):
                self.sdk.chat.completions.create.return_value = completion(
                    finish, "partial"
                )
                result: Result[ModelResponse, str] = await self.client.generate(
                    ModelRequest("")
                )
                self.assertEqual(
                    result, Ok(ModelResponse(expected, [ModelMessage("partial")]))
                )
        self.sdk.chat.completions.create.return_value = completion(
            content=None, refusal="Cannot comply"
        )
        self.assertEqual(
            await self.client.generate(ModelRequest("")),
            Ok(ModelResponse(StopReason.REFUSAL)),
        )

    async def test_malformed_calls_and_empty_choices_are_errors(self) -> None:
        arguments: str
        for arguments in ("not json", "[]", "1"):
            self.sdk.chat.completions.create.return_value = completion(
                "tool_calls",
                None,
                calls=[
                    {
                        "id": "one",
                        "type": "function",
                        "function": {"name": "add", "arguments": arguments},
                    }
                ],
            )
            self.assertIsInstance(await self.client.generate(ModelRequest("")), Err)
        response: ChatCompletion = completion()
        response.choices = []
        self.sdk.chat.completions.create.return_value = response
        self.assertIsInstance(await self.client.generate(ModelRequest("")), Err)

    async def test_errors_do_not_echo_secrets_and_cancellation_propagates(self) -> None:
        self.sdk.chat.completions.create.side_effect = RuntimeError("private-key")
        result: Result[ModelResponse, str] = await self.client.generate(
            ModelRequest("")
        )
        self.assertEqual(result, Err("OpenAI request failed: RuntimeError."))
        self.sdk.chat.completions.create.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.client.generate(ModelRequest(""))

    async def test_context_closes_client_after_failure(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "failed"):
            async with self.client:
                raise RuntimeError("failed")
        self.sdk.close.assert_awaited_once()

    def test_invalid_settings_do_not_construct_sdk(self) -> None:
        self.constructor.reset_mock()
        options: dict[str, Any]
        for options in (
            {"model": " "},
            {"max_tokens": 0},
            {"timeout": 0},
            {"max_retries": -1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                OpenAIModelClient(**options)
        self.constructor.assert_not_called()

    def test_missing_key_has_actionable_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "Set OPENAI_API_KEY"):
                OpenAIModelClient()
