"""Provider-independent model client request and response contracts."""

from dataclasses import dataclass, field
from typing import Any

from agent_harness.agent.messages import Message, ModelMessage, ToolCall

# Tool definitions remain provisional until the tool interface is designed.
ToolDefinition = dict[str, Any]


@dataclass
class ModelRequest:
    instructions: str
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolDefinition] = field(default_factory=list)


@dataclass
class ModelResponse:
    messages: list[ModelMessage | ToolCall] = field(default_factory=list)
