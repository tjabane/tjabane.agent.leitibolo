"""Hosted Hugging Face chat inference with normalized messages and retries."""

import asyncio
import json
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Literal

from huggingface_hub import AsyncInferenceClient, ChatCompletionOutput
from huggingface_hub.errors import LocalTokenNotFoundError

from agent_harness.core.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.library.result import Err, Ok, Result

from ..types import (
    ImageRequest,
    ModelRequest,
    ModelResponse,
    ReasoningEffort,
    StopReason,
)
from ..usage import TokenUsage, completion_usage
from .model_client import ModelClient, image_description

_STOP_REASONS = {
    "stop": StopReason.COMPLETED,
    "tool_calls": StopReason.TOOL_CALL,
    "length": StopReason.OUTPUT_LIMIT,
    "stop_sequence": StopReason.STOP_SEQUENCE,
    "refusal": StopReason.REFUSAL,
    "content_filter": StopReason.CONTENT_FILTER,
}
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class HuggingFaceModelClient(ModelClient):
    """Use a hosted chat model; provider/model must support tools when supplied."""

    def __init__(
        self,
        model: str,
        *,
        token: str | None = None,
        provider: str = "auto",
        max_tokens: int = 2048,
        reasoning_effort: ReasoningEffort | None = None,
        usage: TokenUsage | None = None,
        timeout: float = 60,
        max_retries: int = 2,
        retry_delay: float = 0.5,
        max_retry_delay: float = 30,
    ) -> None:
        if not model.strip():
            raise ValueError("A Hugging Face model ID is required.")
        if max_tokens <= 0 or timeout <= 0:
            raise ValueError("max_tokens and timeout must be positive.")
        if max_retries < 0 or retry_delay < 0 or max_retry_delay < 0:
            raise ValueError("Retry limits and delays cannot be negative.")
        self._client = AsyncInferenceClient(
            model=model, token=token, provider=provider, timeout=timeout
        )
        self._max_tokens: int = max_tokens
        self._reasoning_effort: ReasoningEffort | None = reasoning_effort
        self._usage: TokenUsage | None = usage
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._max_retry_delay = max_retry_delay

    async def __aenter__(self) -> "HuggingFaceModelClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """Release the SDK's HTTP connections."""
        await self._client.close()

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        try:
            messages: list[dict[str, Any]] = _serialize_messages(request)
            tools: list[dict[str, Any]] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
        except Exception as error:
            return Err(f"{type(error).__name__}: {error}")

        return await self._generate(messages, tools, request.tool_choice)

    async def read_image(self, request: ImageRequest) -> Result[str, str]:
        """Describe an image independently of the agent conversation.

        Args:
            request: Image bytes, MIME type, and description instructions.

        Returns:
            Description text or a provider/response error.
        """
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.prompt},
                    {"type": "image_url", "image_url": {"url": request.data_url}},
                ],
            }
        ]
        return image_description(await self._generate(messages, [], "none"))

    async def _generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: Literal["auto", "none"],
    ) -> Result[ModelResponse, str]:
        """Send a chat request with the configured timeout and retry policy.

        Args:
            messages: Provider-specific chat messages.
            tools: Optional tool definitions.
            tool_choice: Whether tool calls are allowed.

        Returns:
            A normalized response or a request/validation error.
        """
        attempt: int
        for attempt in range(self._max_retries + 1):
            try:
                options: dict[str, Any] = (
                    {"tool_choice": "none"} if tool_choice == "none" else {}
                )
                if self._reasoning_effort is not None:
                    options["extra_body"] = {
                        "reasoning_effort": self._reasoning_effort.value
                    }
                effective_tools: list[dict[str, Any]] | None = (
                    None if tool_choice == "none" else (tools or None)
                )
                response: ChatCompletionOutput = await self._client.chat_completion(
                    messages=messages,
                    tools=effective_tools,
                    max_tokens=self._max_tokens,
                    **options,
                )
            except Exception as error:
                if attempt == self._max_retries or not _is_retryable(error):
                    return Err(f"{type(error).__name__}: {error}")
                delay: float | None = self._retry_wait(error, attempt)
                if delay is None:
                    return Err(f"{type(error).__name__}: {error}")
                await asyncio.sleep(delay)
                continue

            try:
                counts: dict[str, int] = completion_usage(
                    getattr(response, "usage", None)
                )
                if self._usage is not None:
                    self._usage.record(counts)
                result: ModelResponse = _normalize_response(response)
                result.usage = counts
                return Ok(result)
            except Exception as error:
                return Err(f"{type(error).__name__}: {error}")

        raise AssertionError("Unreachable retry state")

    def _retry_wait(self, error: Exception, attempt: int) -> float | None:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})
        retry_header = headers.get("Retry-After", "")
        try:
            retry_after = float(retry_header)
        except (TypeError, ValueError):
            try:
                retry_date = parsedate_to_datetime(retry_header)
                retry_after = (retry_date - datetime.now(UTC)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                retry_after = 0
        if retry_after > self._max_retry_delay:
            # End this request rather than retry before the server allows it.
            return None
        backoff = self._retry_delay * (2**attempt) * random.uniform(0.5, 1)
        return min(self._max_retry_delay, max(retry_after, backoff))


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, (LocalTokenNotFoundError, FileNotFoundError, PermissionError)):
        return False
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        return status in _RETRYABLE_STATUS_CODES
    # The SDK's timeout and HTTP transport errors derive from OSError.
    return isinstance(error, OSError)


def _serialize_messages(request: ModelRequest) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})
    for message in request.messages:
        if isinstance(message, UserMessage):
            messages.append({"role": "user", "content": message.content})
        elif isinstance(message, ModelMessage):
            messages.append({"role": "assistant", "content": message.content})
        elif isinstance(message, ToolCall):
            # One assistant message must hold all calls from the same model turn.
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": None})
            messages[-1].setdefault("tool_calls", []).append(
                {
                    "id": message.call_id,
                    "type": "function",
                    "function": {
                        "name": message.name,
                        "arguments": json.dumps(message.arguments),
                    },
                }
            )
        elif isinstance(message, ToolResult):
            content = (
                message.outcome.value
                if isinstance(message.outcome, Ok)
                else json.dumps({"error": message.outcome.error})
            )
            messages.append(
                {"role": "tool", "tool_call_id": message.call_id, "content": content}
            )
        else:
            raise TypeError(f"Unsupported message type: {type(message).__name__}")
    return messages


def _normalize_response(response: ChatCompletionOutput) -> ModelResponse:
    """Normalize finish reasons, text, and function calls from Hugging Face.

    Args:
        response: SDK chat completion output.

    Returns:
        Provider-independent model response.

    Raises:
        ValueError: If no choice exists or response/tool fields are invalid.
    """
    if not response.choices:
        raise ValueError("Hugging Face response contained no choices.")
    choice: Any = response.choices[0]
    stop_reason: StopReason = _STOP_REASONS.get(
        choice.finish_reason, StopReason.UNKNOWN
    )
    messages: list[ModelMessage | ToolCall] = []
    if choice.message.content is not None:
        if not isinstance(choice.message.content, str):
            raise ValueError("Expected text content in Hugging Face response.")
        messages.append(ModelMessage(content=choice.message.content))
    raw_calls: list[Any] = list(choice.message.tool_calls or [])
    if stop_reason == StopReason.COMPLETED and raw_calls:
        stop_reason = StopReason.TOOL_CALL
    if stop_reason == StopReason.TOOL_CALL:
        call: Any
        for call in raw_calls:
            arguments: Any = call.function.arguments
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Tool call arguments must be a JSON object.")
            if not call.id or not call.function.name:
                raise ValueError("Tool calls require an ID and function name.")
            messages.append(
                ToolCall(call_id=call.id, name=call.function.name, arguments=arguments)
            )
    return ModelResponse(stop_reason=stop_reason, messages=messages)
