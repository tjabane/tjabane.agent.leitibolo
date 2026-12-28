"""Create configured agents and manage their model client lifetime."""

import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from agent_harness.agent import Agent, DelegateTool, OrchestratorAgent, ReActAgent
from agent_harness.llm import HuggingFaceModelClient, OpenAIModelClient
from agent_harness.llm.usage import TokenUsage
from agent_harness.tools import (
    BridgePythonTool,
    E2BSandboxSession,
    GeminiMediaProvider,
    LocalSandboxSession,
    MediaProvider,
    MediaTool,
    PythonTool,
    SandboxSession,
    ThinkTool,
    TodoTool,
    WebSearchCache,
    WebSearchTool,
)
from agent_harness.tools.base import Tool
from evals.config import ModelSettings

from .prompts import GAIA_PROMPT

CACHE_TTL_SECONDS: int = 30 * 24 * 60 * 60


def _create_model_client(
    settings: ModelSettings,
    max_tokens: int,
    usage: TokenUsage | None = None,
) -> HuggingFaceModelClient | OpenAIModelClient:
    """Select an OpenAI or Hugging Face client from the provider setting.

    Args:
        settings: Model ID, provider, and corresponding credential.
        max_tokens: Completion token limit.
        usage: Optional run-wide completion counters.

    Returns:
        A client whose lifetime is managed by the evaluation factory.
    """
    if settings.provider == "openai":
        return OpenAIModelClient(
            model=settings.model,
            token=settings.token,
            max_tokens=max_tokens,
            reasoning_effort=settings.reasoning_effort,
            usage=usage,
        )
    return HuggingFaceModelClient(
        model=settings.model,
        provider=settings.provider,
        reasoning_effort=settings.reasoning_effort,
        usage=usage,
        token=settings.token,
        max_tokens=max_tokens,
    )


@asynccontextmanager
async def create_agent(
    settings: ModelSettings,
    *,
    instructions: str = GAIA_PROMPT,
    tool_names: Iterable[str] = ("web_search", "run_python"),
    stateful_python: bool = True,
    delegate: bool = False,
    worker_max_iterations: int = 8,
    python_internet: bool = True,
    sandbox_backend: Literal["e2b", "local"] = "local",
    max_iterations: int = 10,
    max_tokens: int = 2048,
    web_search_cache_path: str | Path | None = ".runs/cache/web_search.sqlite3",
    usage: TokenUsage | None = None,
    media_provider: MediaProvider | None = None,
) -> AsyncGenerator[Agent, None]:
    """Yield a configured agent and close its client when the caller exits.

    Args:
        settings: Hosted model settings.
        instructions: Base instructions for the agent.
        tool_names: Names of tools to enable.
        stateful_python: Share sandbox files and Python state during the run.
        delegate: Enable ``OrchestratorAgent`` with ephemeral ``SubAgent`` workers.
        worker_max_iterations: Maximum model turns per delegated worker call.
        python_internet: Allow outbound connections from sandboxes.
        sandbox_backend: Sandbox backend (``"local"`` or ``"e2b"``).
        max_iterations: Maximum model turns per task.
        max_tokens: Output token limit per model request.
        web_search_cache_path: Persistent SQLite cache path, or ``None`` to disable.
        usage: Optional run-wide completion counters.
        media_provider: Optional multimodal backend for ``media_reader``
            (defaults to ``GeminiMediaProvider`` when ``media_reader`` is enabled).

    Yields:
        An agent with the selected tools and model client.

    Raises:
        ValueError: If execution limits, backend, or tool names are invalid.
    """
    if type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer.")
    if type(worker_max_iterations) is not int or worker_max_iterations <= 0:
        raise ValueError("worker_max_iterations must be a positive integer.")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")
    if sandbox_backend not in ("e2b", "local"):
        raise ValueError(f"Unknown sandbox backend: {sandbox_backend!r}.")

    tool_types: dict[str, type[Tool]] = {
        "run_python": PythonTool,
        "web_search": WebSearchTool,
        "media_reader": MediaTool,
        "delegate_code": DelegateTool,
        "think": ThinkTool,
        "todo": TodoTool,
    }
    names: list[str] = list(dict.fromkeys(tool_names))
    name: str
    for name in names:
        if name not in tool_types:
            raise ValueError(f"Unknown tool: {name!r}.")
    if delegate and not stateful_python:
        raise ValueError("Delegate mode requires stateful_python=True.")

    session: SandboxSession = (
        LocalSandboxSession(stateful=stateful_python, internet=python_internet)
        if sandbox_backend == "local"
        else E2BSandboxSession(stateful=stateful_python, internet=python_internet)
    )
    search_cache: WebSearchCache | None = (
        WebSearchCache(web_search_cache_path, ttl_seconds=CACHE_TTL_SECONDS)
        if web_search_cache_path is not None
        else None
    )

    tools: list[Tool] = []
    needs_delegate: bool = delegate
    for name in names:
        if name == "run_python":
            tools.append(PythonTool(session=session))
        elif name == "web_search":
            tools.append(WebSearchTool(cache=search_cache))
        elif name == "media_reader":
            resolved_provider: MediaProvider = (
                media_provider
                if media_provider is not None
                else GeminiMediaProvider()
            )
            tools.append(
                MediaTool(
                    resolved_provider,
                    session=session if stateful_python else None,
                )
            )
        elif name == "delegate_code":
            needs_delegate = True
        else:
            tools.append(tool_types[name]())

    client: HuggingFaceModelClient | OpenAIModelClient
    async with _create_model_client(settings, max_tokens, usage) as client:
        try:
            if needs_delegate:
                nested: dict[str, Tool] = {
                    "web_search": WebSearchTool(cache=search_cache)
                }
                worker_tools: list[Tool] = [BridgePythonTool(session, nested)]
                extra_tools: list[Tool] = [
                    tool
                    for tool in tools
                    if not isinstance(tool, (TodoTool, ThinkTool, DelegateTool))
                ]
                yield OrchestratorAgent(
                    model_client=client,
                    session=session,
                    subagent_tools=worker_tools,
                    extra_tools=extra_tools,
                    instructions=instructions,
                    max_iterations=max_iterations,
                    subagent_max_iterations=worker_max_iterations,
                    empty_response_retries=2,
                )
            else:
                yield ReActAgent(
                    instructions=instructions,
                    model_client=client,
                    tools=tools,
                    max_iterations=max_iterations,
                    empty_response_retries=2,
                )
        finally:
            if session.stateful:
                await asyncio.to_thread(session.close)
