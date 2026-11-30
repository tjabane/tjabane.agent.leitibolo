"""Conversation content shared by context events and model requests."""

from dataclasses import dataclass, field
from typing import Any, Literal

from agent_harness.library.result import Result


@dataclass
class UserMessage:
    content: str
    type: Literal["user_message"] = field(default="user_message", init=False)


@dataclass
class ModelMessage:
    content: str
    type: Literal["model_message"] = field(default="model_message", init=False)


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = field(default="tool_call", init=False)


@dataclass
class ToolResult:
    call_id: str
    outcome: Result[str, str]
    type: Literal["tool_result"] = field(default="tool_result", init=False)


Message = UserMessage | ModelMessage | ToolCall | ToolResult
