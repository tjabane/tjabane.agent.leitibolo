"""Structured scratchpad tool for pausing to reason and self-reflect."""

from typing import Any

from agent_harness.tools.base import Tool, ToolDefinition


class ThinkTool(Tool):
    """Record intermediate thoughts and self-reflection without side effects."""

    def __init__(self) -> None:
        """Initialize an empty thought log for the current task."""
        self._thoughts: list[str] = []

    @property
    def thoughts(self) -> tuple[str, ...]:
        """Return recorded thoughts for the current task in order.

        Returns:
            Immutable snapshot of recorded thoughts.
        """
        return tuple(self._thoughts)

    def reset(self) -> None:
        """Clear recorded thoughts before starting a new task."""
        self._thoughts = []

    @property
    def definition(self) -> ToolDefinition:
        """Return the model-facing schema for the ``think`` tool.

        Returns:
            Tool definition accepting a single ``thought`` string.
        """
        return ToolDefinition(
            name="think",
            description=(
                "Use this tool to pause and think through complex reasoning, "
                "verify intermediate results against every requirement in the "
                "question (units, rounding, formatting, edge cases), or plan "
                "your next action. It does not fetch new data or execute code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "thought": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Your reasoning, reflection, or verification check."
                        ),
                    }
                },
                "required": ["thought"],
                "additionalProperties": False,
            },
        )

    def execute(self, **kwargs: Any) -> str:
        """Validate and record one thought, returning a brief acknowledgement.

        Args:
            **kwargs: Must contain exactly ``thought``, a nonempty string.

        Returns:
            Short acknowledgement string.

        Raises:
            TypeError: If ``thought`` is missing or unexpected arguments are passed.
            ValueError: If ``thought`` is blank or not a string.
        """
        if set(kwargs) != {"thought"}:
            raise TypeError("think expects exactly one argument: thought.")
        raw_thought: object = kwargs["thought"]
        if not isinstance(raw_thought, str) or not raw_thought.strip():
            raise ValueError("thought must be nonempty text.")
        self._thoughts.append(raw_thought.strip())
        return "Thought recorded."
