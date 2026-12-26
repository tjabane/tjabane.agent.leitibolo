"""Delegate self-contained sub-tasks to an ephemeral worker agent."""

from pathlib import Path
from typing import Any

from agent_harness.agent.agent import Agent, AgentResult
from agent_harness.agent.context import ACTIVE_CALL, Context, Event
from agent_harness.agent.policy import AgentPolicy
from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.library.result import Err
from agent_harness.llm import ModelClient
from agent_harness.tools.python_runner import PythonTool, SandboxSession

_DEFAULT_WORKER_INSTRUCTIONS: str = (
    "You are an ephemeral execution worker handling a single delegated sub-task.\n"
    "1. Execute the requested specification directly using your available tools. "
    "Use Python to fetch, filter, parse, compute, and verify results rather than "
    "guessing.\n"
    "2. Sandbox variables and files persist across delegations—reuse existing "
    "state when referenced and report any new variable names or file paths you "
    "create.\n"
    "3. Return ONLY a concise, verified summary answering the delegated goal "
    "(exact values, extracted evidence, or concrete blockers). Do not dump raw "
    "HTML, long logs, or tracebacks."
)


class DelegateTool(Tool):
    """Run a self-contained sub-task in an ephemeral Agent with isolated context.

    Follows CodeDelegator's Ephemeral-Persistent State Separation (EPSS): the
    worker agent gets a fresh context per call (shielding the parent Delegator
    from debugging noise and raw tool outputs), while optionally sharing a
    persistent E2B ``SandboxSession``. Worker events are copied to the parent
    context with ``parent_call_id`` so traces remain inspectable without
    entering the parent's model requests.
    """

    def __init__(
        self,
        model_client: ModelClient,
        tools: list[Tool],
        *,
        instructions: str = _DEFAULT_WORKER_INSTRUCTIONS,
        max_iterations: int = 8,
        session: SandboxSession | None = None,
        name: str = "delegate_code",
        description: str | None = None,
        policy: AgentPolicy | None = None,
    ) -> None:
        """Configure the ephemeral worker's model, tools, and turn budget.

        Args:
            model_client: Model client used by each ephemeral worker run.
            tools: Tools exposed to the worker (cannot contain a DelegateTool).
            instructions: Base system instructions for the worker.
            max_iterations: Maximum model turns allowed per delegated sub-task.
            session: Optional persistent E2B sandbox session shared across calls.
            name: Tool name exposed to the parent Delegator.
            description: Optional custom tool description.
            policy: Optional agent policy for the worker.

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
        self._instructions: str = instructions
        self._max_iterations: int = max_iterations
        self.session: SandboxSession | None = session
        self._name: str = name.strip()
        self._description: str = description or (
            "Delegate a self-contained coding, web research, file-parsing, or "
            "verification sub-task to an ephemeral worker agent with its own "
            "isolated context. The worker shares the persistent Python sandbox "
            "(variables and files survive across calls) and returns only a "
            "concise, verified result."
        )
        self._policy: AgentPolicy | None = policy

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
            Remote path inside the E2B sandbox.

        Raises:
            RuntimeError: If no stateful sandbox session is configured.
        """
        if self.session is None or not self.session.stateful:
            raise RuntimeError(
                "DelegateTool requires a stateful SandboxSession to stage files."
            )
        return PythonTool(session=self.session).stage_file(local_path)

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

        parent_active: tuple[Context, str] | None = ACTIVE_CALL.get()
        worker: Agent = Agent(
            instructions=self._instructions,
            model_client=self._model_client,
            tools=self._tools,
            max_iterations=self._max_iterations,
            policy=self._policy,
            empty_response_retries=2,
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
