"""Model-to-tool execution loop."""
from agent_harness.llm.types import ModelResponse
from agent_harness.agent.tool import Tool
from dataclasses import dataclass
from agent_harness.agent.messages import UserMessage, ModelMessage, ToolCall, ToolResult
from agent_harness.agent.context import Context
from agent_harness.llm import ModelClient, ModelRequest, StopReason

@dataclass
class AgentResult:
    result: str
    context: Context

class Agent:

    def __init__(self,instructions: str, model_client: ModelClient, tools: list[Tool], max_iterations: int = 10) -> None:
        self.instructions: str = instructions
        self.model_client: ModelClient = model_client
        self.tools: list[Tool] = tools
        self.max_iterations: int = max_iterations

    async def run(self, query: str) -> AgentResult:
        context: Context = Context()
        context.add_event(UserMessage(content=query))
        for _ in range(self.max_iterations):
            request = ModelRequest(
                instructions=self.instructions,
                messages=[event.message for event in context.events],
                tools=[tool.definition for tool in self.tools]
            )
            response: ModelResponse = await self.model_client.generate(request)
            if response.stop_reason == StopReason.COMPLETED:
                for message in response.messages:
                    if isinstance(message, ModelMessage):
                        context.add_event(message)
                        return AgentResult(result=message.content, context=context)
            if response.stop_reason == StopReason.TOOL_CALL:
                tool_calls = [message for message in response.messages if isinstance(message, ToolCall)]
                tool_results =  await self._execute_tool_calls(tool_calls, context)
                
                    
        raise RuntimeError("Max iterations reached without a final result.")

    async def _execute_tool_calls(self, tool_calls: list[ToolCall], context: Context) -> list[ToolResult]:
        tools_by_name = {tool.definition.name: tool for tool in self.tools}
        tool_results = []
        for tool_call in tool_calls:
            context.add_event(tool_call)
            tool = tools_by_name.get(tool_call.name)
            if tool is None:
                raise ValueError(f"Unknown tool: {tool_call.name}")

            content = tool.execute(**tool_call.arguments)
            tool_result = ToolResult(call_id=tool_call.call_id, content=content)
            context.add_event(message=tool_result)
            tool_results.append(tool_result)
        return tool_results
