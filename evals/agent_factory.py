"""Create configured agents and manage their model client lifetime."""

import asyncio
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from agent_harness.agent import Agent, OrchestratorAgent, ReActAgent
from agent_harness.llm import HuggingFaceModelClient, OpenAIModelClient
from agent_harness.llm.usage import TokenUsage
from agent_harness.tools import (
    AudioTranscriberTool,
    BaseSandboxSession,
    BridgePythonTool,
    DelegateTool,
    ExaSearchTool,
    FileReaderTool,
    ImageReaderTool,
    LocalSandboxSession,
    MathTool,
    PythonTool,
    SandboxSession,
    ShellTool,
    TodoTool,
    VideoReaderTool,
    WebBrowseTool,
    WebSearchTool,
)
from agent_harness.tools.base import Tool
from evals.config import ModelSettings

from .observations import WEB_TOOLS, Audit, EvaluationCache, ObservedTool
from .prompts import GAIA_PROMPT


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
async def _vision_client_context(
    default_client: HuggingFaceModelClient | OpenAIModelClient,
    vision_settings: ModelSettings | None,
    max_tokens: int,
    usage: TokenUsage | None,
) -> AsyncGenerator[HuggingFaceModelClient | OpenAIModelClient, None]:
    """Yield a dedicated vision client when configured, or reuse the main client.

    Args:
        default_client: Main agent model client.
        vision_settings: Optional separate model settings for ``media_reader``.
        max_tokens: Completion token limit.
        usage: Optional run-wide completion counters.

    Yields:
        Managed model client for image inspection.
    """
    if vision_settings is None:
        yield default_client
        return
    vision_client: HuggingFaceModelClient | OpenAIModelClient
    async with _create_model_client(
        vision_settings, max_tokens, usage
    ) as vision_client:
        yield vision_client


@asynccontextmanager
async def create_agent(
    settings: ModelSettings,
    *,
    instructions: str = GAIA_PROMPT,
    tool_names: Iterable[str] = ("math", "web_search"),
    stateful_python: bool = False,
    bridge: bool = False,
    delegate: bool = False,
    worker_max_iterations: int = 8,
    python_internet: bool = False,
    sandbox_backend: Literal["e2b", "local"] = "e2b",
    max_iterations: int = 10,
    max_tokens: int = 2048,
    web_search_cache_path: str | Path | None = ".runs/cache/web_search.sqlite3",
    audit: Audit | None = None,
    usage: TokenUsage | None = None,
    vision_settings: ModelSettings | None = None,
) -> AsyncGenerator[Agent, None]:
    """Yield a configured agent and close its client when the caller exits.

    Args:
        settings: Hosted model settings.
        instructions: Base instructions for the agent.
        tool_names: Names of tools to enable.
        bridge: Expose web tools only inside Python.
        python_internet: Allow outbound connections from E2B sandboxes.
        stateful_python: Share E2B files and Python state during the agent context.
        max_iterations: Maximum model turns per task.
        max_tokens: Output token limit per model request.
        web_search_cache_path: Persistent cache location, or None to disable it.
        audit: Optional run-wide observation policy and counters.
        usage: Optional run-wide completion counters.
        vision_settings: Optional separate model settings for ``media_reader``.

    Yields:
        An agent with the selected tools and model client.

    Raises:
        ValueError: If execution limits or tool names are invalid.
    """
    if type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer.")
    if type(worker_max_iterations) is not int or worker_max_iterations <= 0:
        raise ValueError("worker_max_iterations must be a positive integer.")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer.")

    tool_types: dict[str, type[Tool]] = {
        "math": MathTool,
        "run_python": PythonTool,
        "run_shell": ShellTool,
        "web_search": WebSearchTool,
        "exa_search": ExaSearchTool,
        "web_browse": WebBrowseTool,
        "file_reader": FileReaderTool,
        "media_reader": ImageReaderTool,
        "audio_transcriber": AudioTranscriberTool,
        "video_reader": VideoReaderTool,
        "delegate_code": DelegateTool,
        "todo": TodoTool,
    }
    names: list[str] = list(dict.fromkeys(tool_names))
    name: str
    for name in names:
        if name not in tool_types:
            raise ValueError(f"Unknown tool: {name!r}.")
    if bridge and delegate:
        raise ValueError("Cannot enable both bridge and delegate modes together.")
    if sandbox_backend not in ("e2b", "local"):
        raise ValueError(f"Unknown sandbox backend: {sandbox_backend!r}.")
    tools: list[Tool] = []
    session: BaseSandboxSession = (
        LocalSandboxSession(stateful=stateful_python, internet=python_internet)
        if sandbox_backend == "local"
        else SandboxSession(stateful=stateful_python, internet=python_internet)
    )
    if bridge and (names != ["run_python"] or not stateful_python):
        raise ValueError("The bridge requires persistent run_python alone.")
    if delegate and not stateful_python:
        raise ValueError("Delegate mode requires stateful_python=True.")
    nested: dict[str, Tool] = {}
    needs_media_reader: bool = False
    needs_delegate: bool = delegate
    for name in ["web_search", "web_browse"] if (bridge or delegate) else []:
        cache: EvaluationCache | None = (
            EvaluationCache(web_search_cache_path, name, audit)
            if web_search_cache_path is not None
            else None
        )
        web_tool: Tool = tool_types[name](cache=cache)
        if audit:
            web_tool = ObservedTool(web_tool, audit)
        nested[name] = web_tool

    if not bridge:
        for name in names:
            if name == "run_python":
                tools.append(PythonTool(session=session))
            elif name == "run_shell":
                tools.append(ShellTool(session=session))
            elif name == "media_reader":
                needs_media_reader = True
            elif name == "delegate_code":
                needs_delegate = True
            elif name == "audio_transcriber":
                tools.append(
                    AudioTranscriberTool(
                        session=session if stateful_python else None,
                    )
                )
            elif name == "video_reader":
                tools.append(
                    VideoReaderTool(
                        session=session if stateful_python else None,
                    )
                )
            elif name in WEB_TOOLS:
                web_cache: EvaluationCache | None = (
                    EvaluationCache(web_search_cache_path, name, audit)
                    if web_search_cache_path is not None
                    else None
                )
                tool: Tool = tool_types[name](cache=web_cache)
                if audit:
                    tool = ObservedTool(tool, audit)
                tools.append(tool)
            else:
                tools.append(tool_types[name]())

    if bridge:
        tools.append(BridgePythonTool(session, nested))

    client: HuggingFaceModelClient | OpenAIModelClient
    vision_client: HuggingFaceModelClient | OpenAIModelClient
    async with _create_model_client(settings, max_tokens, usage) as client:
        async with _vision_client_context(
            client,
            vision_settings if needs_media_reader else None,
            max_tokens,
            usage,
        ) as vision_client:
            if needs_media_reader:
                tools.append(
                    ImageReaderTool(
                        vision_client,
                        session=session if stateful_python else None,
                    )
                )
            try:
                if needs_delegate:
                    worker_tools: list[Tool] = [
                        BridgePythonTool(session, nested)
                        if nested
                        else PythonTool(session=session)
                    ]
                    extra_tools: list[Tool] = [
                        tool
                        for tool in tools
                        if not isinstance(tool, (TodoTool, DelegateTool))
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
