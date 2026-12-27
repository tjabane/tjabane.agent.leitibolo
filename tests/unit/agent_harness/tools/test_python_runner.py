"""Offline checks for the E2B Python tool."""

import os
import unittest
from unittest.mock import MagicMock, Mock, patch

from e2b import CommandExitException

from agent_harness.tools import PythonTool, SandboxSession, ShellTool


@patch.dict(os.environ, {"E2B_API_KEY": "test"})
@patch("agent_harness.tools.python_runner.Sandbox.create")
class PythonToolTests(unittest.TestCase):
    def test_output_and_cleanup(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        sandbox.run_code.return_value = Mock(
            logs=Mock(stdout=["hello\n"], stderr=["warning\n"]),
            results=[Mock(text="42")],
            error=None,
        )
        self.assertEqual(
            PythonTool().execute("print('hello')\n6*7"), "hello\nstderr: warning\n42"
        )
        create.assert_called_once_with(timeout=60, allow_internet_access=False)
        create.return_value.__exit__.assert_called_once()

    def test_preserves_error_after_long_output(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        error: Mock = Mock(value="division by zero")
        error.name = "ZeroDivisionError"
        sandbox.run_code.return_value = Mock(
            logs=Mock(stdout=["x" * 10000], stderr=[]), results=[], error=error
        )
        output: str = PythonTool().execute("print('x' * 10000)\n1/0")
        self.assertIn("[output truncated]", output)
        self.assertTrue(output.endswith("ZeroDivisionError: division by zero"))

    def test_invalid_input(self, create: MagicMock) -> None:
        with self.assertRaises(ValueError):
            PythonTool().execute(" ")
        with (
            patch.dict(os.environ, clear=True),
            self.assertRaisesRegex(ValueError, "E2B_API_KEY"),
        ):
            PythonTool().execute("42")
        create.assert_not_called()

    def test_cleanup_on_timeout(self, create: MagicMock) -> None:
        sandbox: MagicMock = create.return_value.__enter__.return_value
        sandbox.run_code.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            PythonTool().execute("while True: pass")
        create.return_value.__exit__.assert_called_once()

    def test_stateful_reuse_and_reset(self, create: MagicMock) -> None:
        runner: PythonTool = PythonTool(stateful=True)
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

    def test_shared_shell_and_python(self, create: MagicMock) -> None:
        session: SandboxSession = SandboxSession(stateful=True, internet=True)
        shell: ShellTool = ShellTool(session=session)
        python: PythonTool = PythonTool(session=session)
        sandbox: MagicMock = create.return_value
        sandbox.commands.run.return_value = Mock(exit_code=0, stdout="ok\n", stderr="")
        sandbox.run_code.return_value = Mock(
            logs=Mock(stdout=[], stderr=[]), results=[], error=None
        )
        self.assertEqual(shell.execute("echo ok"), "Exit code: 0\nok")
        sandbox.commands.run.assert_called_once_with("bash -c 'echo ok'", timeout=20)
        python.execute("x = 42")
        sandbox.run_code.assert_called_once_with("x = 42", timeout=20)
        create.assert_called_once_with(timeout=300, allow_internet_access=True)
        session.close()
        sandbox.kill.assert_called_once()

    def test_shell_errors(self, create: MagicMock) -> None:
        shell: ShellTool = ShellTool()
        with self.assertRaises(ValueError):
            shell.execute(" ")
        create.assert_not_called()
        sandbox: MagicMock = create.return_value.__enter__.return_value
        sandbox.commands.run.side_effect = CommandExitException(
            stderr="oops", stdout="x" * 9000, exit_code=3, error=None
        )
        output: str = shell.execute("exit 3")
        self.assertTrue(output.startswith("Exit code: 3"))
        self.assertIn("[output truncated]", output)
        self.assertTrue(output.endswith("stderr: oops"))
        create.return_value.__exit__.assert_called_once()
