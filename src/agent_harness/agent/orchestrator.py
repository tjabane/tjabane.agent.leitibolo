"""Orchestrator agent implementing Ephemeral-Persistent State Separation."""

import asyncio
from collections.abc import Sequence
from pathlib import Path

from agent_harness.agent.delegate import DelegateTool
from agent_harness.agent.react import ReActAgent
from agent_harness.hooks import AgentHook
from agent_harness.llm import ModelClient
from agent_harness.sessions import SessionStore
from agent_harness.tools.base import Tool
from agent_harness.tools.planning import ThinkTool, TodoTool
from agent_harness.tools.sandbox import (
    LocalSandboxSession,
    PythonTool,
    SandboxSession,
)

DEFAULT_ORCHESTRATOR_INSTRUCTIONS: str = (
    "You are the Persistent Delegator. Plan with `todo` and delegate all web "
    "research, file parsing, computation, and verification to `delegate_code`.\n"
    "1. Plan & Track: On your first turn, call `todo` to break the question "
    "into concrete, ordered steps covering every requirement, source/attachment, "
    "calculation, and output-format rule. Pair `todo` updates with your next "
    "tool call rather than spending status-only turns.\n"
    "2. Delegate Clearly: For each coding, web search, browsing, parsing, or "
    "verification step, call `delegate_code` with a self-contained `goal` "
    "(stating exact outputs/checks needed) and any relevant `context` (file "
    "paths, URLs, or persisted sandbox variable names). The ephemeral subagent "
    "runs Python with built-in `web_search` against a shared persistent "
    "sandbox and returns only concise verified results.\n"
    "3. Recover & Verify: Use `think` to verify intermediate results and "
    "check every constraint (units, rounding, formatting, edge cases) before "
    "acting or answering. If a delegated sub-task reports a failure or "
    "incomplete evidence, refine the specification and re-delegate. Use any "
    "multimodal tools directly for images, audio, or video when needed.\n"
    "4. Final Gate: Before submitting FINAL ANSWER, you MUST call `think` to "
    "audit your candidate answer against every unit, rounding, ordering, "
    "wording, and evidence requirement in the original question. Do NOT submit "
    "FINAL ANSWER until every `todo` item is verified and marked 'completed'. "
    "Put `FINAL ANSWER:` on its own final line."
)


class OrchestratorAgent(ReActAgent):
    """Multi-agent orchestrator that plans with ``todo`` and delegates to subagents."""

    def __init__(
        self,
        model_client: ModelClient,
        *,
        session: SandboxSession | None = None,
        subagent_tools: Sequence[Tool] | None = None,
        extra_tools: Sequence[Tool] = (),
        instructions: str = "",
        max_iterations: int = 10,
        subagent_max_iterations: int = 8,
        empty_response_retries: int = 2,
        session_store: SessionStore | None = None,
        hooks: Sequence[AgentHook] = (),
    ) -> None:
        """Configure the Orchestrator with built-in planning and delegation tools.

        Args:
            model_client: Injected model client shared by the orchestrator and
                its ephemeral subagents.
            session: Stateful sandbox session shared across subagent delegations
                and attachment staging. Defaults to a stateful
                ``LocalSandboxSession``.
            subagent_tools: Tools exposed to each ephemeral subagent. Defaults to
                ``[PythonTool(session=session)]``.
            extra_tools: Optional additional tools exposed directly to the
                orchestrator (e.g., ``media_reader``, ``audio_transcriber``,
                ``video_reader``).
            instructions: Optional task- or benchmark-specific instructions
                appended after the Orchestrator's built-in architecture prompt.
            max_iterations: Maximum orchestrator turns per task.
            subagent_max_iterations: Maximum turns per delegated subagent call.
            empty_response_retries: Retries on empty COMPLETED responses.
            session_store: Optional async store for persisting conversation
                sessions across runs.
            hooks: Optional lifecycle hooks executed in onion order.

        Raises:
            ValueError: If ``session`` is not stateful or if ``extra_tools``
                duplicates built-in ``todo`` or ``delegate_code`` tools.
        """
        resolved_session: SandboxSession = (
            session
            if session is not None
            else LocalSandboxSession(stateful=True, internet=True)
        )
        if not resolved_session.stateful:
            raise ValueError("OrchestratorAgent requires a stateful sandbox session.")
        self.session: SandboxSession = resolved_session

        self._todo_tool: TodoTool = TodoTool()
        self._think_tool: ThinkTool = ThinkTool()
        resolved_subagent_tools: list[Tool] = (
            list(subagent_tools)
            if subagent_tools is not None
            else [PythonTool(session=self.session)]
        )
        self._delegate_tool: DelegateTool = DelegateTool(
            model_client=model_client,
            tools=resolved_subagent_tools,
            max_iterations=subagent_max_iterations,
            session=self.session,
        )

        extra_list: list[Tool] = list(extra_tools)
        tool: Tool
        for tool in extra_list:
            if isinstance(tool, (TodoTool, ThinkTool, DelegateTool)):
                raise ValueError(
                    "OrchestratorAgent provides todo, think, and delegate_code "
                    "by default; do not pass them in extra_tools."
                )

        combined_instructions: str = (
            f"{DEFAULT_ORCHESTRATOR_INSTRUCTIONS}\n\n{instructions.strip()}"
            if instructions.strip()
            else DEFAULT_ORCHESTRATOR_INSTRUCTIONS
        )
        super().__init__(
            instructions=combined_instructions,
            model_client=model_client,
            tools=[
                self._todo_tool,
                self._think_tool,
                self._delegate_tool,
                *extra_list,
            ],
            max_iterations=max_iterations,
            empty_response_retries=empty_response_retries,
            session_store=session_store,
            hooks=hooks,
        )

    async def _prepare_run(
        self,
        query: str,
        attachments: Sequence[Path],
    ) -> str:
        """Reset todo state and stage attachments into the shared sandbox.

        Args:
            query: Raw user task prompt.
            attachments: Optional local file paths attached to this task.

        Returns:
            Query augmented with staged sandbox paths.

        Raises:
            FileNotFoundError: If an attachment path does not exist.
        """
        self._todo_tool.reset()
        self._think_tool.reset()
        if not attachments:
            return query

        prepared: str = query
        path: Path
        for path in attachments:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Download the attachment and set file_path to its local path: "
                    f"{path}"
                )
            remote: str = await asyncio.to_thread(self.session.stage_file, path)
            prepared += f"\n\nAttached file in the Python sandbox: {remote}"
        return prepared

    async def _cleanup_run(self) -> None:
        """Close the shared stateful sandbox session after the task completes."""
        await asyncio.to_thread(self.session.close)
