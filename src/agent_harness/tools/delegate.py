"""Delegate self-contained sub-tasks to an ephemeral CodeWorkerAgent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_harness.core.context import ACTIVE_CALL, Context, Event
from agent_harness.library.result import Err
from agent_harness.tools.base import Tool, ToolDefinition
from agent_harness.tools.sandbox import BaseSandboxSession

if TYPE_CHECKING:
    from agent_harness.agent.base import AgentResult
    from agent_harness.llm.clients.model_client import ModelClient


class DelegateTool(Tool):
    """Run a self-contained sub-task in an ephemeral CodeWorkerAgent.

    Follows CodeDelegator's Ephemeral-Persistent State Separation (EPSS): the
    worker agent gets a fresh context per call (shielding the parent Delegator
    from debugging noise and raw tool outputs), while optionally sharing a
    persistent ``BaseSandboxSession``. Worker events are copied to the parent
    context with ``parent_call_id`` so traces remain inspectable without
    entering the parent's model requests.
    """

    def __init__(
        self,
        model_client: ModelClient,
        tools: list[Tool],
        *,
        instructions: str | None = None,
        max_iterations: int = 8,
        session: BaseSandboxSession | None = None,
        name: str = "delegate_code",
        description: str | None = None,
    ) -> None:
        """Configure the ephemeral worker's model, tools, and turn budget.

        Args:
            model_client: Model client used by each ephemeral worker run.
            tools: Tools exposed to the worker (cannot contain a DelegateTool).
            instructions: Base system instructions for the worker.
            max_iterations: Maximum model turns allowed per delegated sub-task.
            session: Optional persistent sandbox session shared across calls.
            name: Tool name exposed to the parent Delegator.
            description: Optional custom tool description.

        Raises:
            ValueError: If name, tools, max_iterations, or recursion rules are
                invalid.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("DelegateTool name must be nonempty text.")
        if type(max_iterations) is not int or max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer.")
        if not tools:
            raise ValueError("DelegateTool requires at least one worker tool.")
        tool: Tool
        for tool in tools:
            if isinstance(tool, DelegateTool):
                raise ValueError(
                    "Nested DelegateTool instances are not allowed by default."
                )
        self._model_client: ModelClient = model_client
        self._tools: list[Tool] = list(tools)
        self._instructions: str | None = instructions
        self._max_iterations: int = max_iterations
        self.session: BaseSandboxSession | None = session
        self._name: str = name.strip()
        self._description: str = description or (
            "Delegate a self-contained coding, web research, file-parsing, or "
            "verification sub-task to an ephemeral worker agent with its own "
            "isolated context. The worker shares the persistent Python sandbox "
            "(variables and files survive across calls) and returns only a "
            "concise, verified result."
        )

    @property
    def definition(self) -> ToolDefinition:
        """Return the model-facing delegation schema.

        Returns:
            Tool definition accepting a sub-task ``goal`` and optional ``context``.
        """
        return ToolDefinition(
            name=self._name,
            description=self._description,
            parameters={
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Clear, self-contained specification of what the "
                            "worker should accomplish and what exact output or "
                            "verification to return."
                        ),
                    },
                    "context": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Optional known facts, URLs, file paths, or "
                            "persisted sandbox variable names from prior steps."
                        ),
                    },
                },
                "required": ["goal"],
                "additionalProperties": False,
            },
        )

    def stage_file(self, local_path: Path) -> str:
        """Upload a local attachment into the shared stateful sandbox.

        Args:
            local_path: Host file path to stage for worker and media tools.

        Returns:
            Path inside the sandbox.

        Raises:
            RuntimeError: If no stateful sandbox session is configured.
        """
        if self.session is None or not self.session.stateful:
            raise RuntimeError(
                "DelegateTool requires a stateful sandbox session to stage files."
            )
        return self.session.stage_file(local_path)

    def close(self) -> None:
        """Close the shared stateful sandbox session, if any."""
        if self.session is not None and self.session.stateful:
            self.session.close()

    async def execute(self, **kwargs: Any) -> str:
        """Spawn an ephemeral worker agent, record nested events, and return summary.

        Args:
            **kwargs: Tool arguments containing ``goal`` and optional ``context``.

        Returns:
            The worker agent's concise final response.

        Raises:
            TypeError: If ``goal`` is missing or unexpected arguments are supplied.
            ValueError: If ``goal`` or optional ``context`` is blank or non-text.
            RuntimeError: If the worker agent fails to produce an answer.
        """
        keys: set[str] = set(kwargs)
        if "goal" not in keys or not keys <= {"goal", "context"}:
            raise TypeError(
                f"{self._name} expects goal and optional context arguments."
            )
        goal_arg: object = kwargs["goal"]
        if not isinstance(goal_arg, str) or not goal_arg.strip():
            raise ValueError("Goal must be nonempty text.")
        context_arg: object = kwargs.get("context")
        query: str = goal_arg.strip()
        if context_arg is not None:
            if not isinstance(context_arg, str) or not context_arg.strip():
                raise ValueError("Context must be nonempty text when provided.")
            query = f"{query}\n\nContext:\n{context_arg.strip()}"

        from agent_harness.agent.worker import (
            DEFAULT_WORKER_INSTRUCTIONS,
            CodeWorkerAgent,
        )

        parent_active: tuple[Context, str] | None = ACTIVE_CALL.get()
        worker: CodeWorkerAgent = CodeWorkerAgent(
            instructions=(
                self._instructions
                if self._instructions is not None
                else DEFAULT_WORKER_INSTRUCTIONS
            ),
            model_client=self._model_client,
            tools=self._tools,
            max_iterations=self._max_iterations,
        )
        worker_result: AgentResult = await worker.run(query=query)

        if parent_active is not None:
            parent_context: Context
            parent_call_id: str
            parent_context, parent_call_id = parent_active
            event: Event
            for event in worker_result.context.events:
                parent_context.add_event(event.message, parent_call_id=parent_call_id)

        if isinstance(worker_result.result, Err):
            raise RuntimeError(
                f"Delegated sub-task failed: {worker_result.result.error}"
            )
        return worker_result.result.value
