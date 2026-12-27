"""Ephemeral execution worker agent for delegated sub-tasks."""

from collections.abc import Sequence

from agent_harness.agent.loop import ToolLoopAgent
from agent_harness.llm import ModelClient
from agent_harness.tools.base import Tool

DEFAULT_WORKER_INSTRUCTIONS: str = (
    "You are an ephemeral execution worker handling a single delegated sub-task.\n"
    "1. Execute the requested specification directly using your available tools. "
    "Use Python to fetch, filter, parse, compute, and verify results rather than "
    "guessing.\n"
    "2. Sandbox variables and files persist across delegationsâ€”reuse existing "
    "state when referenced and report any new variable names or file paths you "
    "create.\n"
    "3. Return ONLY a concise, verified summary answering the delegated goal "
    "(exact values, extracted evidence, or concrete blockers). Do not dump raw "
    "HTML, long logs, or tracebacks."
)


class CodeWorkerAgent(ToolLoopAgent):
    """Ephemeral worker that runs one delegated sub-task against a shared sandbox."""

    def __init__(
        self,
        model_client: ModelClient,
        tools: Sequence[Tool],
        *,
        instructions: str = DEFAULT_WORKER_INSTRUCTIONS,
        max_iterations: int = 8,
        empty_response_retries: int = 2,
    ) -> None:
        """Configure the worker agent.

        Args:
            model_client: Injected model client for worker turns.
            tools: Execution tools exposed to the worker.
            instructions: Worker system instructions.
            max_iterations: Maximum model turns for a single delegated sub-task.
            empty_response_retries: Retries on empty COMPLETED responses.

        Raises:
            ValueError: If ``tools`` is empty or turn/retry limits are invalid.
        """
        if not tools:
            raise ValueError("CodeWorkerAgent requires at least one tool.")
        super().__init__(
            instructions=instructions,
            model_client=model_client,
            tools=tools,
            max_iterations=max_iterations,
            empty_response_retries=empty_response_retries,
        )

    async def _cleanup_run(self) -> None:
        """Preserve the shared sandbox session owned by the parent orchestrator."""
        return None
