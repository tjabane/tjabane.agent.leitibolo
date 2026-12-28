"""Interactive terminal entry point for talking to an agent."""

import argparse
import asyncio
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from uuid import uuid4

from agent_harness.agent import Agent, AgentResult, OrchestratorAgent, ReActAgent
from agent_harness.hooks import AgentHook
from agent_harness.library.result import Err, Ok
from agent_harness.llm import HuggingFaceModelClient, ModelClient, OpenAIModelClient
from agent_harness.memory import (
    InMemoryMemoryStore,
    MemoryEntry,
    MemoryStore,
    SemanticMemoryHook,
)
from agent_harness.sessions import InMemorySessionStore, SessionStore
from agent_harness.tools.base import Tool
from agent_harness.tools.sandbox import (
    BridgePythonTool,
    LocalSandboxSession,
    PythonTool,
)
from agent_harness.tools.web import WebSearchTool

DEFAULT_HF_MODEL: str = "google/gemma-4-31B-it"
DEFAULT_CHAT_INSTRUCTIONS: str = (
    "You are a helpful AI assistant in an interactive terminal conversation. "
    "Respond naturally and concisely, maintaining context across turns. "
    "Use your available tools when computation, code execution, or web search "
    "helps answer the user's request."
)

_HELP_TEXT: str = (
    "Commands:\n"
    "  /new          Start a new session\n"
    "  /memories     List saved cross-session memories\n"
    "  /help         Show this help text\n"
    "  /exit, /quit  Exit the chat"
)


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding env vars.

    Args:
        path: Path to the optional ``.env`` file.
    """
    if not path.is_file():
        return
    raw_line: str
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line: str = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key: str
        value: str
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def build_model_client(
    *,
    provider: str = "hf",
    model: str | None = None,
) -> ModelClient:
    """Create a configured ``ModelClient`` from CLI flags and environment vars.

    Args:
        provider: Model provider (``"hf"`` by default, or ``"openai"``).
        model: Optional model ID override. Defaults to ``MODEL_NAME`` (or
            ``DEFAULT_HF_MODEL`` for Hugging Face / ``"gpt-5"`` for OpenAI).

    Returns:
        Configured ``ModelClient`` instance.

    Raises:
        ValueError: If required provider credentials or model ID are missing.
    """
    if provider == "hf":
        hf_model: str = model or os.environ.get("MODEL_NAME") or DEFAULT_HF_MODEL
        hf_provider: str = os.environ.get("MODEL_PROVIDER") or "auto"
        return HuggingFaceModelClient(
            model=hf_model,
            token=os.environ.get("HF_TOKEN"),
            provider=hf_provider,
        )
    if provider == "openai":
        openai_model: str = model or os.environ.get("MODEL_NAME") or "gpt-5"
        return OpenAIModelClient(model=openai_model)
    raise ValueError(f"Unsupported provider: {provider!r}")


def build_agent(
    model_client: ModelClient,
    *,
    mode: str = "react",
    max_iterations: int = 10,
    session_store: SessionStore | None = None,
    hooks: Sequence[AgentHook] = (),
) -> Agent:
    """Construct the agent with local Python, optional web search, and hooks.

    Args:
        model_client: Model client backing the agent.
        mode: Agent architecture (``"react"`` or ``"orchestrator"``).
        max_iterations: Maximum model turns per user message.
        session_store: Optional async store for persisting conversation history.
        hooks: Optional lifecycle hooks executed around run, model, and tools.

    Returns:
        Configured ``Agent``.

    Raises:
        ValueError: If ``mode`` is not recognized.
    """
    has_tavily: bool = bool(os.environ.get("TAVILY_API_KEY"))
    if mode == "react":
        tools: list[Tool] = [PythonTool(stateful=True, internet=True)]
        if has_tavily:
            tools.append(WebSearchTool())
        return ReActAgent(
            instructions=DEFAULT_CHAT_INSTRUCTIONS,
            model_client=model_client,
            tools=tools,
            max_iterations=max_iterations,
            empty_response_retries=2,
            session_store=session_store,
            hooks=hooks,
        )
    if mode == "orchestrator":
        sandbox: LocalSandboxSession = LocalSandboxSession(
            stateful=True, internet=True
        )
        subagent_tools: list[Tool] = (
            [BridgePythonTool(session=sandbox, tools={"web_search": WebSearchTool()})]
            if has_tavily
            else [PythonTool(session=sandbox)]
        )
        return OrchestratorAgent(
            model_client=model_client,
            session=sandbox,
            subagent_tools=subagent_tools,
            max_iterations=max_iterations,
            session_store=session_store,
            hooks=hooks,
        )
    raise ValueError(f"Unsupported mode: {mode!r}")


async def run_chat_loop(
    agent: Agent,
    *,
    session_id: str | None = None,
    memory_store: MemoryStore | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> str:
    """Run an interactive terminal prompt loop backed by ``agent.run()``.

    Args:
        agent: Configured agent (with ``session_store``) to talk to.
        session_id: Optional initial session ID; generates a UUID when omitted.
        memory_store: Optional semantic memory store inspected by ``/memories``.
        input_fn: Synchronous prompt reader (injectable for tests).
        output_fn: Output sink for terminal lines (injectable for tests).

    Returns:
        The session ID active when the loop exited.
    """
    active_session_id: str = session_id if session_id is not None else str(uuid4())
    output_fn(
        f"Chat started (session {active_session_id}). "
        "Type /help for commands, /exit to quit."
    )

    while True:
        try:
            raw: str = await asyncio.to_thread(input_fn, "\nYou> ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nBye!")
            return active_session_id

        text: str = raw.strip()
        if not text:
            continue

        if text in ("/exit", "/quit"):
            output_fn("Bye!")
            return active_session_id
        if text == "/help":
            output_fn(_HELP_TEXT)
            continue
        if text == "/memories":
            if memory_store is None:
                output_fn("No memory store configured.")
                continue
            entries: list[MemoryEntry] = await memory_store.list_memories()
            if not entries:
                output_fn("No saved memories yet.")
            else:
                lines: list[str] = ["Saved memories:"]
                entry: MemoryEntry
                for entry in entries:
                    lines.append(f"  - {entry.content}")
                output_fn("\n".join(lines))
            continue
        if text == "/new":
            active_session_id = str(uuid4())
            output_fn(f"Started new session {active_session_id}.")
            continue

        agent_result: AgentResult = await agent.run(
            text, session_id=active_session_id
        )
        if isinstance(agent_result.result, Ok):
            output_fn(f"\nAgent> {agent_result.result.value}")
        elif isinstance(agent_result.result, Err):
            output_fn(f"\nError> {agent_result.result.error}")


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the terminal chat entry point.

    Returns:
        Configured ``argparse.ArgumentParser``.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="agent-harness",
        description="Have an interactive terminal conversation with the agent.",
    )
    parser.add_argument(
        "--provider",
        choices=("hf", "openai"),
        default="hf",
        help="Model provider (default: hf).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"Model ID (default: MODEL_NAME env var, or {DEFAULT_HF_MODEL} for hf)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("react", "orchestrator"),
        default="react",
        help="Agent architecture to run (default: react).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum model turns per user message (default: 10).",
    )
    return parser


async def _async_main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, initialize the client/agent, and run the chat loop.

    Args:
        argv: Optional command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success, non-zero on configuration error).
    """
    _load_dotenv()
    parser: argparse.ArgumentParser = _build_parser()
    args: argparse.Namespace = parser.parse_args(argv)

    try:
        client: ModelClient = build_model_client(
            provider=args.provider,
            model=args.model,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    session_store: SessionStore = InMemorySessionStore()
    memory_store: MemoryStore = InMemoryMemoryStore()
    async with client:
        memory_hook: SemanticMemoryHook = SemanticMemoryHook(
            memory_store=memory_store,
            model_client=client,
        )
        agent: Agent = build_agent(
            client,
            mode=args.mode,
            max_iterations=args.max_iterations,
            session_store=session_store,
            hooks=[memory_hook],
        )
        await run_chat_loop(agent, memory_store=memory_store)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Synchronous CLI entry point for ``python -m agent_harness``.

    Args:
        argv: Optional command-line arguments.

    Returns:
        Process exit code.
    """
    return asyncio.run(_async_main(argv))
