"""Model-to-tool execution loop."""

import asyncio
import inspect
from collections.abc import Awaitable
from contextvars import Token
from dataclasses import dataclass

from agent_harness.agent.context import ACTIVE_CALL, Context
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.agent.policy import AgentPolicy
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
        *,
        policy: AgentPolicy | None = None,
    ) -> None:
        """Configure the agent and apply its instruction policy once.

        Args:
            instructions: Base instructions for each task.
            model_client: Client used to generate model responses.
            tools: Tools available throughout the execution loop.
            max_iterations: Maximum model turns per task.
            policy: Instruction policy; defaults to communicating the turn budget.
        """
        self.policy: AgentPolicy = policy if policy is not None else AgentPolicy()
        self.instructions: str = self.policy.amend_instructions(
            instructions=instructions, max_iterations=max_iterations
        )
        self.model_client: ModelClient = model_client
        self.tools: list[Tool] = tools
        self.max_iterations: int = max_iterations

    async def run(self, query: str) -> AgentResult:
        context: Context = Context()
        context.add_event(message=UserMessage(content=query))
        iteration: int
        for iteration in range(self.max_iterations):
            instructions: str = self.instructions
            if iteration == self.max_iterations - 1:
                instructions = self.policy.final_turn_instructions(self.instructions)
            request: ModelRequest = ModelRequest(
                instructions=instructions,
                messages=[
                    event.message
                    for event in context.events
                    if event.parent_call_id is None
                ],
                tools=[tool.definition for tool in self.tools],
                tool_choice="auto",
            )
            model_result: Result[ModelResponse, str] = await self.model_client.generate(
                request
            )
            if isinstance(model_result, Err):
                return AgentResult(result=model_result, context=context)

            response: ModelResponse = model_result.value
            if response.stop_reason in (StopReason.COMPLETED, StopReason.STOP_SEQUENCE):
                message: ModelMessage | ToolCall
                for message in response.messages:
                    if isinstance(message, ModelMessage):
                        context.add_event(message)
                        return AgentResult(
                            result=Ok(value=message.content), context=context
                        )
            elif response.stop_reason == StopReason.TOOL_CALL:
                tool_calls: list[ToolCall] = [
                    message
                    for message in response.messages
                    if isinstance(message, ToolCall)
                ]
                if tool_calls:
                    context.add_events(messages=tool_calls)
                    tool_results: list[ToolResult] = await self._execute_tool_calls(
                        tool_calls, context
                    )
                    context.add_events(messages=tool_results)
                    continue
            elif response.stop_reason == StopReason.OUTPUT_LIMIT:
                context.add_events(
                    message
                    for message in response.messages
                    if isinstance(message, ModelMessage)
                )

            return AgentResult(
                result=Err(error=response.stop_reason.error_message),
                context=context,
            )
        return AgentResult(
            result=Err(error="Max iterations reached without a final result."),
            context=context,
        )

    async def _execute_tool_calls(
        self, tool_calls: list[ToolCall], context: Context | None = None
    ) -> list[ToolResult]:
        tools_by_name: dict[str, Tool] = {
            tool.definition.name: tool for tool in self.tools
        }
        tool_results: list[ToolResult] = []
        for tool_call in tool_calls:
            token: Token[tuple[Context, str] | None] = ACTIVE_CALL.set(
                (context, tool_call.call_id) if context else None
            )
            try:
                tool: Tool | None = tools_by_name.get(tool_call.name)
                if tool is None:
                    raise ValueError(f"Unknown tool: {tool_call.name}")
                output: str | Awaitable[str]
                if inspect.iscoroutinefunction(tool.execute):
                    output = tool.execute(**tool_call.arguments)
                else:
                    execution: asyncio.Task[str | Awaitable[str]] = asyncio.create_task(
                        asyncio.to_thread(tool.execute, **tool_call.arguments)
                    )
                    try:
                        output = await asyncio.shield(execution)
                    except asyncio.CancelledError:
                        # Threads cannot be cancelled. Finish this bounded tool call
                        # before the worker closes, then preserve cancellation.
                        await asyncio.gather(execution, return_exceptions=True)
                        raise
                content: str = await output if inspect.isawaitable(output) else output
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
            finally:
                ACTIVE_CALL.reset(token)
        return tool_results
