"""Unit tests for the structured TodoTool checklist."""

import unittest

from agent_harness.tools.planning import TodoItem, TodoTool


class TodoToolTests(unittest.TestCase):
    """Verify checklist updates, validation, formatting, and per-task reset."""

    def test_creates_updates_and_resets_checklist(self) -> None:
        """Replace checklist items cleanly and reset state between tasks."""
        tool: TodoTool = TodoTool()
        first: str = tool.execute(
            items=[
                {"task": "Extract prose fractions", "status": "in_progress"},
                {"task": "Solve sample problems in Python", "status": "pending"},
            ]
        )
        self.assertEqual(
            first,
            "[-] 1. Extract prose fractions\n"
            "[ ] 2. Solve sample problems in Python\n"
            "Remaining: 2/2",
        )
        self.assertEqual(
            tool.items,
            (
                TodoItem("Extract prose fractions", "in_progress"),
                TodoItem("Solve sample problems in Python", "pending"),
            ),
        )

        second: str = tool.execute(
            items=[
                {"task": "Extract prose fractions", "status": "completed"},
                {"task": "Solve sample problems in Python", "status": "completed"},
            ]
        )
        self.assertIn("Remaining: 0/2", second)

        tool.reset()
        self.assertEqual(tool.items, ())

    def test_rejects_invalid_arguments_and_items(self) -> None:
        """Validate argument keys, item structure, status enum, and length."""
        tool: TodoTool = TodoTool()
        with self.assertRaises(TypeError):
            tool.execute()
        with self.assertRaises(TypeError):
            tool.execute(items=[], extra=True)
        with self.assertRaises(ValueError):
            tool.execute(items=[])
        with self.assertRaises(ValueError):
            tool.execute(items=[{"task": "  ", "status": "pending"}])
        with self.assertRaises(ValueError):
            tool.execute(items=[{"task": "Step", "status": "done"}])
        with self.assertRaises(ValueError):
            tool.execute(items=[{"task": "Step"}])
        with self.assertRaises(ValueError):
            tool.execute(
                items=[{"task": f"Step {i}", "status": "pending"} for i in range(13)]
            )
