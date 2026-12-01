"""Model-to-tool execution loop."""

from dataclasses import dataclass

from agent_harness.agent.context import Context
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.agent.tool import Tool
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, StopReason
from agent_harness.llm.types import ModelResponse


@dataclass
class AgentResult:
    result: Result[str, str]
    context: Context


class Agent:
    def __init__(
        self,
        instructions: str,
        model_client: ModelClient,
        tools: list[Tool],
        max_iterations: int = 10,
    ) -> None:
        self.instructions: str = instructions
        self.model_client: ModelClient = model_client
        self.tools: list[Tool] = tools
        self.max_iterations: int = max_iterations

    async def run(self, query: str) -> AgentResult:
        context: Context = Context()
        context.add_event(message=UserMessage(content=query))
        for iteration in range(self.max_iterations):
            remaining = self.max_iterations - iteration
            final_turn = bool(self.tools) and remaining == 1
            instructions = self.instructions
            if self.tools:
                instructions += (
                    f"\n\nYou have {remaining} model turns remaining, "
                    "including this one. "
                    "Use tool results already available. Avoid repeating successful "
                    "calculations or searches unless new evidence requires it. "
                    "Once you have enough information, return the final answer "
                    "in the user's requested units and format."
                )
            if final_turn:
                instructions += (
                    "\nThis is your final turn. Tools are disabled. Return your best "
                    "supported final answer now; if evidence is insufficient, say so."
                )
            request = ModelRequest(
                instructions=instructions,
                messages=[event.message for event in context.events],
                tools=[] if final_turn else [tool.definition for tool in self.tools],
                tool_choice="none" if final_turn else "auto",
            )
            model_result: Result[ModelResponse, str] = await self.model_client.generate(
                request
            )
            if isinstance(model_result, Err):
                return AgentResult(result=model_result, context=context)

            response: ModelResponse = model_result.value
            if response.stop_reason in (StopReason.COMPLETED, StopReason.STOP_SEQUENCE):
                for message in response.messages:
                    if isinstance(message, ModelMessage):
                        context.add_event(message)
                        return AgentResult(
                            result=Ok(value=message.content), context=context
                        )
            elif response.stop_reason == StopReason.TOOL_CALL:
                if final_turn:
                    return AgentResult(
                        result=Err("Max iterations reached without a final result."),
                        context=context,
                    )
                tool_calls: list[ToolCall] = [
                    message
                    for message in response.messages
                    if isinstance(message, ToolCall)
                ]
                if tool_calls:
                    context.add_events(messages=tool_calls)
                    tool_results: list[ToolResult] = await self._execute_tool_calls(
                        tool_calls
                    )
                    context.add_events(messages=tool_results)
                    continue

            return AgentResult(
                result=Err(error=response.stop_reason.error_message),
                context=context,
            )
        return AgentResult(
            result=Err(error="Max iterations reached without a final result."),
            context=context,
        )

    async def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        tools_by_name: dict[str, Tool] = {
            tool.definition.name: tool for tool in self.tools
        }
        tool_results: list[ToolResult] = []
        for tool_call in tool_calls:
            try:
                tool: Tool | None = tools_by_name.get(tool_call.name)
                if tool is None:
                    raise ValueError(f"Unknown tool: {tool_call.name}")
                content: str = tool.execute(**tool_call.arguments)
                tool_result: ToolResult = ToolResult(
                    call_id=tool_call.call_id, outcome=Ok(value=content)
                )
                tool_results.append(tool_result)
            except Exception as error:
                tool_result: ToolResult = ToolResult(
                    call_id=tool_call.call_id,
                    outcome=Err(error=f"{type(error).__name__}: {error}"),
                )
                tool_results.append(tool_result)
        return tool_results
