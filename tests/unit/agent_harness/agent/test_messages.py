"""Tool outcomes distinguish successful values from errors."""

import unittest

from agent_harness.agent.messages import ToolResult
from agent_harness.library.result import Err, Ok


class ToolResultTests(unittest.TestCase):
    def test_success_can_be_checked_without_matching(self) -> None:
        result = ToolResult(call_id="call_1", outcome=Ok(""))

        self.assertIsInstance(result.outcome, Ok)
        self.assertNotIsInstance(result.outcome, Err)
        if isinstance(result.outcome, Ok):
            self.assertEqual(result.outcome.value, "")

    def test_failure_preserves_error_and_call_id(self) -> None:
        result = ToolResult(call_id="call_2", outcome=Err("Missing argument: b"))

        self.assertEqual(result.call_id, "call_2")
        self.assertIsInstance(result.outcome, Err)
        self.assertNotIsInstance(result.outcome, Ok)
        if isinstance(result.outcome, Err):
            self.assertEqual(result.outcome.error, "Missing argument: b")


if __name__ == "__main__":
    unittest.main()
