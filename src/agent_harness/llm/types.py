"""Provider-independent model client request and response contracts."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from agent_harness.agent.messages import Message, ModelMessage, ToolCall

# Tool definitions remain provisional until the tool interface is designed.
ToolDefinition = dict[str, Any]


@dataclass
class ModelRequest:
    instructions: str
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)


class StopReason(StrEnum):
    """Common generation outcomes supplied by provider clients."""

    COMPLETED = "completed"
    TOOL_CALL = "tool_call"
    OUTPUT_LIMIT = "output_limit"
    STOP_SEQUENCE = "stop_sequence"
    REFUSAL = "refusal"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"


@dataclass
class ModelResponse:
    stop_reason: StopReason
    messages: list[ModelMessage | ToolCall] = field(default_factory=list)
