"""Provider-independent model client request and response contracts."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from agent_harness.agent.messages import Message, ModelMessage, ToolCall
from agent_harness.agent.tool import ToolDefinition


@dataclass
class ModelRequest:
    instructions: str
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)
    tool_choice: Literal["auto", "none"] = "auto"
    response_schema: dict[str, Any] | None = None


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
