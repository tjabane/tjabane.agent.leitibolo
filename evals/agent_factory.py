"""Create configured agents and manage their model client lifetime."""

from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager

from agent_harness.agent.agent import Agent
from agent_harness.config import ModelSettings
from agent_harness.llm import HuggingFaceModelClient
from agent_harness.tools import MathTool, WebSearchTool


@asynccontextmanager
async def create_agent(
    settings: ModelSettings,
    *,
    instructions: str = (
        "Answer the question accurately. Use the available tools when needed. "
        "Follow the requested units and rounding. Return only the final answer."
    ),
    tool_names: Iterable[str] = ("math", "web_search"),
    max_iterations: int = 10,
    max_tokens: int = 2048,
) -> AsyncGenerator[Agent, None]:
    """Yield an agent, closing its client when the caller exits the context."""
    if type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer.")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")

    tool_types = {"math": MathTool, "web_search": WebSearchTool}
    names = list(dict.fromkeys(tool_names))
    for name in names:
        if name not in tool_types:
            raise ValueError(f"Unknown tool: {name!r}.")
    tools = [tool_types[name]() for name in names]

    async with HuggingFaceModelClient(
        model=settings.model,
        provider=settings.provider,
        token=settings.token,
        max_tokens=max_tokens,
    ) as client:
        yield Agent(
            instructions=instructions,
            model_client=client,
            tools=tools,
            max_iterations=max_iterations,
        )
