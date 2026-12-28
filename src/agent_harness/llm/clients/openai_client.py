"""OpenAI chat completions implementing the provider-independent model contract."""

import json
import os
from types import TracebackType
from typing import Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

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

_STOP_REASONS: dict[str, StopReason] = {
    "stop": StopReason.COMPLETED,
    "tool_calls": StopReason.TOOL_CALL,
    "length": StopReason.OUTPUT_LIMIT,
    "content_filter": StopReason.CONTENT_FILTER,
}


class OpenAIModelClient(ModelClient):
    """Translate text, tool history, and structured output requests for OpenAI."""

    def __init__(
        self,
        model: str = "gpt-5",
        *,
        token: str | None = None,
        max_tokens: int = 8192,
        reasoning_effort: ReasoningEffort | None = None,
        usage: TokenUsage | None = None,
        timeout: float = 120,
        max_retries: int = 2,
    ) -> None:
        """Configure the client and SDK retries.

        Args:
            model: OpenAI model ID.
            token: API key, defaulting to OPENAI_API_KEY.
            max_tokens: Completion budget, including reasoning tokens.
            reasoning_effort: Optional effort to request on every completion.
            usage: Optional aggregate for returned completion usage.
            timeout: Per-request timeout in seconds.
            max_retries: SDK retries for transient transport and server errors.

        Raises:
            ValueError: If the API key is missing or model/limits are invalid.
        """
        if not model.strip():
            raise ValueError("An OpenAI model ID is required.")
        if max_tokens <= 0 or timeout <= 0 or max_retries < 0:
            raise ValueError(
                "Token/timeout limits must be positive; retries nonnegative."
            )
        resolved_token: str | None = token or os.environ.get("OPENAI_API_KEY")
        if not resolved_token:
            raise ValueError("Set OPENAI_API_KEY to use an OpenAI model client.")
        self._model: str = model
        self._max_tokens: int = max_tokens
        self._reasoning_effort: ReasoningEffort | None = reasoning_effort
        self._usage: TokenUsage | None = usage
        self._client: AsyncOpenAI = AsyncOpenAI(
            api_key=resolved_token, timeout=timeout, max_retries=max_retries
        )

    async def __aenter__(self) -> "OpenAIModelClient":
        """Return this client for managed use.

        Returns:
            This configured client.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release SDK connections when leaving the context.

        Args:
            exc_type: Exception type, if exiting due to a failure.
            exc_value: Active exception, if any.
            traceback: Active exception traceback, if any.
        """
        await self.close()

    async def close(self) -> None:
        """Release SDK HTTP connections."""
        await self._client.close()

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        """Generate one response, leaving cancellation and tool execution to callers.

        Args:
            request: Instructions, conversation, tools, and optional JSON schema.

        Returns:
            A normalized response or an explicit provider/validation error.
        """
        try:
            options: dict[str, Any] = {
                "model": self._model,
                "messages": _serialize_messages(request),
                "max_completion_tokens": self._max_tokens,
                "store": False,
            }
            if request.tools:
                options["tools"] = [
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
                options["tool_choice"] = request.tool_choice
            if request.response_schema is not None:
                options["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "strict": True,
                        "schema": request.response_schema,
                    },
                }
            return await self._generate(options)
        except Exception as error:
            # Avoid echoing provider response bodies or request data in errors.
            return Err(f"OpenAI request failed: {type(error).__name__}.")

    async def read_image(self, request: ImageRequest) -> Result[str, str]:
        """Describe an image independently of the agent conversation.

        Args:
            request: Image bytes, MIME type, and description instructions.

        Returns:
            Description text or a provider/response error.
        """
        return image_description(
            await self._generate(
                {
                    "model": self._model,
                    "max_completion_tokens": self._max_tokens,
                    "store": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": request.prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": request.data_url,
                                        "detail": "high",
                                    },
                                },
                            ],
                        }
                    ],
                }
            )
        )

    async def _generate(self, options: dict[str, Any]) -> Result[ModelResponse, str]:
        """Send provider options using the configured SDK limits and retries.

        Args:
            options: OpenAI chat completion arguments.

        Returns:
            A normalized response or a sanitized request error.
        """
        if self._reasoning_effort is not None:
            options["reasoning_effort"] = self._reasoning_effort.value
        try:
            response: ChatCompletion = await self._client.chat.completions.create(
                **options
            )
            counts: dict[str, int] = completion_usage(response.usage)
            if self._usage is not None:
                self._usage.record(counts)
            result: ModelResponse = _normalize_response(response)
            result.usage = counts
            return Ok(result)
        except Exception as error:
            if getattr(error, "param", None) == "reasoning_effort":
                return Err("OpenAI rejected reasoning_effort for this model.")
            return Err(f"OpenAI request failed: {type(error).__name__}.")


def _serialize_messages(request: ModelRequest) -> list[dict[str, Any]]:
    """Translate recorded conversation into OpenAI chat messages.

    Args:
        request: Instructions and recorded conversation to translate.

    Returns:
        Chat messages with grouped function calls and paired results.

    Raises:
        TypeError: If the conversation contains an unsupported message type.
    """
    messages: list[dict[str, Any]] = []
    if request.instructions:
        messages.append({"role": "developer", "content": request.instructions})
    message: UserMessage | ModelMessage | ToolCall | ToolResult
    for message in request.messages:
        if isinstance(message, UserMessage):
            messages.append({"role": "user", "content": message.content})
        elif isinstance(message, ModelMessage):
            messages.append({"role": "assistant", "content": message.content})
        elif isinstance(message, ToolCall):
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
            content: str = (
                message.outcome.value
                if isinstance(message.outcome, Ok)
                else json.dumps({"error": message.outcome.error})
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": message.call_id,
                    "content": content,
                }
            )
        else:
            raise TypeError(f"Unsupported message type: {type(message).__name__}")
    return messages


def _normalize_response(response: ChatCompletion) -> ModelResponse:
    """Normalize finish reasons, text, refusals, and function calls.

    Args:
        response: SDK chat completion.

    Returns:
        Provider-independent response preserving partial text on truncation.

    Raises:
        ValueError: If no choice exists or function call arguments are invalid.
    """
    if not response.choices:
        raise ValueError("OpenAI response contained no choices.")
    choice: Any = response.choices[0]
    reason: StopReason = _STOP_REASONS.get(choice.finish_reason, StopReason.UNKNOWN)
    messages: list[ModelMessage | ToolCall] = []
    if choice.message.refusal:
        return ModelResponse(StopReason.REFUSAL)
    if choice.message.content is not None:
        messages.append(ModelMessage(choice.message.content))
    raw_calls: list[Any] = list(choice.message.tool_calls or [])
    if reason == StopReason.COMPLETED and raw_calls:
        reason = StopReason.TOOL_CALL
    if reason == StopReason.TOOL_CALL:
        call: Any
        for call in raw_calls:
            if call.type != "function":
                raise ValueError("Only function tool calls are supported.")
            arguments: Any = json.loads(call.function.arguments)
            if not isinstance(arguments, dict) or not call.id or not call.function.name:
                raise ValueError("Tool calls require IDs, names, and JSON objects.")
            messages.append(ToolCall(call.id, call.function.name, arguments))
    return ModelResponse(reason, messages)
