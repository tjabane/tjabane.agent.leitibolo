"""Model-to-tool execution loop."""
from agent_harness.agent.tool import Tool
from dataclasses import dataclass
from agent_harness.agent.messages import UserMessage
from agent_harness.agent.context import Context
from agent_harness.llm import ModelClient

@dataclass
class AgentResult:
    result: str
    context: Context

class Agent:

    def __init__(self, model_client: ModelClient, tools: list[Tool]):
        self.model_client: ModelClient = model_client
        self.tools: list[Tool] = tools

    def run(self, query: str) -> AgentResult:
       context: Context = Context()
       context.add_event(UserMessage(content=query))
       return AgentResult(result="Not implemented", context=context)
       # it should send the message to the model
       # if the model response is a tool call(s), it should execute the tool(s)
       # if the model response is a message, it should return the message and the context
       # if the model response is an error, it should return the error and the context
       # But first let me implement a failing test. 