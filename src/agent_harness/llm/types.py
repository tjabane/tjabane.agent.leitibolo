"""Provider-independent model client request and response contracts."""

import base64
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from agent_harness.agent.messages import Message, ModelMessage, ToolCall
from agent_harness.agent.tool import ToolDefinition


@dataclass(frozen=True)
class ImageRequest:
    """An isolated image description request without conversation history."""

    data: bytes
    media_type: str = "image/png"
    prompt: str = "Describe this image in detail, including visible text."

    @property
    def data_url(self) -> str:
        """Encode the image for transport.

        Returns:
            The image bytes as a base64 data URL.
        """
        encoded: str = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.media_type};base64,{encoded}"


@dataclass
class ModelRequest:
    instructions: str
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)
    tool_choice: Literal["auto", "none"] = "auto"
    response_schema: dict[str, Any] | None = None


class ReasoningEffort(StrEnum):
    """Requested reasoning level. Omit the setting for provider defaults."""

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class StopReason(StrEnum):
    """Common generation outcomes supplied by provider clients."""

    COMPLETED = "completed"
    TOOL_CALL = "tool_call"
    OUTPUT_LIMIT = "output_limit"
    STOP_SEQUENCE = "stop_sequence"
    REFUSAL = "refusal"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"

    @property
    def error_message(self) -> str:
        """Describe a stop reason that did not produce a usable answer or call."""
        return _STOP_REASON_ERRORS[self]


_STOP_REASON_ERRORS = {
    StopReason.COMPLETED: "Completed response contained no model answer.",
    StopReason.STOP_SEQUENCE: "Stop-sequence response contained no model answer.",
    StopReason.TOOL_CALL: "Tool-call response contained no tool calls.",
    StopReason.OUTPUT_LIMIT: "Model output limit reached.",
    StopReason.REFUSAL: "Model refused the request.",
    StopReason.CONTENT_FILTER: "Model output was blocked by a content filter.",
    StopReason.UNKNOWN: "Unknown model stop reason.",
}


@dataclass
class ModelResponse:
    stop_reason: StopReason
    messages: list[ModelMessage | ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict, compare=False)
