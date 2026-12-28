"""Offline checks for E2BSandboxSession and PythonTool."""

import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from agent_harness.tools import E2BSandboxSession, PythonTool


@patch.dict(os.environ, {"E2B_API_KEY": "test"})
@patch("agent_harness.tools.sandbox.backends.e2b.Sandbox.create")
class PythonToolTests(unittest.TestCase):
    def test_output_and_cleanup(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        sandbox.run_code.return_value = Mock(
            logs=Mock(stdout=["hello\n"], stderr=["warning\n"]),
            results=[Mock(text="42")],
            error=None,
        )
        tool: PythonTool = PythonTool(session=E2BSandboxSession())
        self.assertEqual(
            tool.execute("print('hello')\n6*7"), "hello\nstderr: warning\n42"
        )
        create.assert_called_once_with(timeout=60, allow_internet_access=False)
        create.return_value.__exit__.assert_called_once()

    def test_preserves_error_after_long_output(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        error: Mock = Mock(value="division by zero", traceback="")
        error.name = "ZeroDivisionError"
        sandbox.run_code.return_value = Mock(
            logs=Mock(stdout=["x" * 10000], stderr=[]), results=[], error=error
        )
        tool: PythonTool = PythonTool(session=E2BSandboxSession())
        output: str = tool.execute("print('x' * 10000)\n1/0")
        self.assertIn("[output truncated]", output)
        self.assertTrue(output.endswith("ZeroDivisionError: division by zero"))

    def test_invalid_input(self, create: MagicMock) -> None:
        tool: PythonTool = PythonTool(session=E2BSandboxSession())
        with self.assertRaises(ValueError):
            tool.execute(" ")
        with (
            patch.dict(os.environ, clear=True),
            self.assertRaisesRegex(ValueError, "E2B_API_KEY"),
        ):
            tool.execute("42")
        create.assert_not_called()

    def test_cleanup_on_timeout(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        sandbox.run_code.side_effect = TimeoutError
        tool: PythonTool = PythonTool(session=E2BSandboxSession())
        with self.assertRaises(TimeoutError):
            tool.execute("while True: pass")
        create.return_value.__exit__.assert_called_once()

    def test_stateful_reuse_and_reset(self, create: MagicMock) -> None:
        runner: PythonTool = PythonTool(session=E2BSandboxSession(stateful=True))
        first: MagicMock = MagicMock()
        second: MagicMock = MagicMock()
        create.side_effect = [first, second]
        sandbox: MagicMock
        for sandbox in (first, second):
            sandbox.run_code.return_value = Mock(
                logs=Mock(stdout=[], stderr=[]), results=[], error=None
            )
        create.assert_not_called()
        runner.execute("x = 42")
        runner.execute("print(x)")
        create.assert_called_once_with(timeout=300, allow_internet_access=False)
        self.assertEqual(first.run_code.call_count, 2)
        runner.close()
        runner.close()
        first.kill.assert_called_once()
        runner.execute("print('new session')")
        second.run_code.assert_called_once_with("print('new session')", timeout=20)
        runner.close()
        second.kill.assert_called_once()
