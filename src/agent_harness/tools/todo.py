"""Structured task-breakdown checklist tool for multi-step agent runs."""

from dataclasses import dataclass
from typing import Any, Literal

from agent_harness.agent.tool import Tool, ToolDefinition

TodoStatus = Literal["pending", "in_progress", "completed"]
_VALID_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "completed"})
_STATUS_MARKERS: dict[str, str] = {
    "pending": "[ ]",
    "in_progress": "[-]",
    "completed": "[x]",
}
_MAX_ITEMS: int = 12


@dataclass(frozen=True)
class TodoItem:
    """One step in an agent's task checklist."""

    task: str
    status: TodoStatus


class TodoTool(Tool):
    """Maintain an ordered per-task checklist of steps and their statuses."""

    def __init__(self) -> None:
        """Initialize an empty checklist."""
        self._items: list[TodoItem] = []

    @property
    def items(self) -> tuple[TodoItem, ...]:
        """Return the current checklist items in order.

        Returns:
            Immutable snapshot of the checklist items.
        """
        return tuple(self._items)

    def reset(self) -> None:
        """Clear all checklist items before starting a new task."""
        self._items = []

    @property
    def definition(self) -> ToolDefinition:
        """Return the checklist tool definition.

        Returns:
            The ``todo`` tool schema accepting an ordered list of steps.
        """
        return ToolDefinition(
            name="todo",
            description=(
                "Create or update the ordered task checklist for the current "
                "question. Always pass the full list of steps with statuses "
                "('pending', 'in_progress', or 'completed'). Returns the "
                "formatted checklist and remaining step count."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": _MAX_ITEMS,
                        "description": "Ordered list of concrete task steps.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {
                                    "type": "string",
                                    "minLength": 1,
                                    "description": "Short description of the step.",
                                },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                    "description": "Current status of the step.",
                                },
                            },
                            "required": ["task", "status"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        )

    def execute(self, **kwargs: Any) -> str:
        """Replace the checklist with validated items and return a summary.

        Args:
            **kwargs: Must contain exactly ``items``, a list of dicts with
                ``task`` and ``status`` keys.

        Returns:
            Formatted checklist and count of remaining incomplete steps.

        Raises:
            TypeError: If ``items`` is missing or unexpected arguments are passed.
            ValueError: If ``items`` is empty, too long, or contains invalid entries.
        """
        if set(kwargs) != {"items"}:
            raise TypeError("todo expects exactly one argument: items.")
        raw_items: object = kwargs["items"]
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("items must be a non-empty list of checklist steps.")
        if len(raw_items) > _MAX_ITEMS:
            raise ValueError(f"items may contain at most {_MAX_ITEMS} steps.")

        parsed: list[TodoItem] = []
        entry: object
        for entry in raw_items:
            if not isinstance(entry, dict) or set(entry) != {"task", "status"}:
                raise ValueError(
                    "Each checklist item must be an object with 'task' and 'status'."
                )
            task_text: object = entry["task"]
            status_val: object = entry["status"]
            if not isinstance(task_text, str) or not task_text.strip():
                raise ValueError("Each checklist item requires a non-empty task.")
            if not isinstance(status_val, str) or status_val not in _VALID_STATUSES:
                raise ValueError(
                    "Each checklist status must be 'pending', 'in_progress', "
                    "or 'completed'."
                )
            parsed.append(
                TodoItem(
                    task=task_text.strip(),
                    status=status_val,  # type: ignore[arg-type]
                )
            )

        self._items = parsed
        lines: list[str] = [
            f"{_STATUS_MARKERS[item.status]} {index}. {item.task}"
            for index, item in enumerate(self._items, 1)
        ]
        remaining: int = sum(1 for item in self._items if item.status != "completed")
        lines.append(f"Remaining: {remaining}/{len(self._items)}")
        return "\n".join(lines)
