"""Run Python and Bash in E2B."""

import os
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from e2b import (
    CommandExitException,
    CommandResult,
    SandboxUnreachableException,
    TimeoutException,
)
from e2b_code_interpreter import Execution, Result, Sandbox

from agent_harness.tools.base import Tool, ToolDefinition
from agent_harness.tools.sandbox import BaseSandboxSession


class SandboxSession(BaseSandboxSession):
    """Own the E2B sandbox used by sequential tool calls."""

    def __init__(self, *, stateful: bool = False, internet: bool = False) -> None:
        """Configure sandbox reuse.

        Args:
            internet: Allow outbound internet access from the sandbox.
            stateful: Keep a sandbox until close() is called.
        """
        super().__init__(stateful=stateful, internet=internet)
        self._sandbox: Sandbox | None = None

    def stage_file(self, path: Path) -> str:
        """Upload a local attachment into the persistent E2B sandbox.

        Args:
            path: Local attachment path to upload.

        Returns:
            Absolute sandbox path under ``/home/user/``.

        Raises:
            ValueError: If the session is not stateful.
            OSError: If reading or verifying the attachment fails.
        """
        if not self.stateful:
            raise ValueError("Attachments require a persistent sandbox.")
        remote: str = f"/home/user/{path.name}"
        content: bytes = path.read_bytes()
        sandbox: Sandbox
        attempt: int
        for attempt in range(2):
            try:
                with self.acquire() as sandbox:
                    sandbox.files.write(remote, content)
                    if sandbox.files.read(remote, format="bytes") != content:
                        raise OSError("Sandbox attachment verification failed.")
                break
            except (SandboxUnreachableException, TimeoutException):
                if attempt:
                    raise
                self.close()
        return remote

    def close(self) -> None:
        """Terminate the current session and discard its state."""
        if self._sandbox is not None:
            sandbox: Sandbox = self._sandbox
            self._sandbox = None
            try:
                sandbox.kill()
            except Exception:
                # Best-effort teardown; sandboxes auto-expire on E2B if kill times out.
                pass

    @contextmanager
    def acquire(self) -> Iterator[Sandbox]:
        """Provide a shared sandbox or a temporary one for a single call.

        Yields:
            A sandbox with the configured network policy.

        Raises:
            ValueError: If E2B credentials are missing.
        """
        if not os.getenv("E2B_API_KEY"):
            raise ValueError("Set E2B_API_KEY to use E2B tools.")
        if self.stateful:
            if self._sandbox is None:
                self._sandbox = Sandbox.create(
                    timeout=300, allow_internet_access=self.internet
                )
            yield self._sandbox
        else:
            sandbox: Sandbox
            with Sandbox.create(
                timeout=60, allow_internet_access=self.internet
            ) as sandbox:
                yield sandbox


class SandboxTool(Tool):
    """Base for tools that can share an E2B session."""

    def __init__(
        self,
        *,
        session: BaseSandboxSession | None = None,
        stateful: bool = False,
        internet: bool = False,
    ) -> None:
        """Bind a tool to an existing session or create a lazy session.

        Args:
            session: Shared session that owns sandbox and network settings.
            stateful: Keep the new sandbox until close() is called.
            internet: Enable outbound traffic for a new sandbox.
        """
        self.session: BaseSandboxSession = session or SandboxSession(
            stateful=stateful, internet=internet
        )

    def close(self) -> None:
        """Close the underlying session for all tools sharing it."""
        self.session.close()


class PythonTool(SandboxTool):
    """Run Python snippets in E2B."""

    timeout_seconds: int = 20

    def stage_file(self, path: Path) -> str:
        """Copy a harness-selected attachment into this question's sandbox.

        Args:
            path: Local attachment supplied by the evaluation harness.

        Returns:
            Absolute sandbox path.

        Raises:
            ValueError: The session cannot persist files.
            OSError: Reading or verifying the attachment failed.
        """
        return self.session.stage_file(path)

    @property
    def definition(self) -> ToolDefinition:
        scope: str = (
            "Variables, imports, functions and files persist across calls "
            "for this question. "
            if self.session.stateful
            else "Each call starts fresh. Include all inputs and imports. "
        )
        network: str = (
            "Internet access enabled." if self.session.internet else "No internet."
        )
        return ToolDefinition(
            name="run_python",
            description=(
                f"Run Python in E2B for up to {self.timeout_seconds} seconds. {scope}"
                f"{network} No local project files. "
                "Use print() or a final expression to return text."
            ),
            parameters={
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        )

    def execute(self, code: str) -> str:
        """Run Python and collect text observations.

        Args:
            code: Python source for one execution.

        Returns:
            Bounded text output, including any Python exception.

        Raises:
            ValueError: If the source or E2B credentials are missing.
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Provide non-empty Python code.")
        sandbox: Sandbox
        with self.session.acquire() as sandbox:
            execution: Execution = self._run(sandbox, code)

        parts: list[str] = ["".join(execution.logs.stdout).rstrip()]
        if execution.logs.stderr:
            parts.append("stderr: " + "".join(execution.logs.stderr).rstrip())
        result: Result
        for result in execution.results:
            if result.text:
                parts.append(result.text)
        if execution.error:
            parts.append(f"{execution.error.name}: {execution.error.value}")
        output: str = "\n".join(filter(None, parts))
        return _bounded(output or "No text output.")

    def _run(self, sandbox: Sandbox, code: str) -> Execution:
        return sandbox.run_code(code, timeout=self.timeout_seconds)


def _bounded(output: str) -> str:
    """Limit model observations while preserving both ends of the output.

    Args:
        output: Text returned by E2B.

    Returns:
        A bounded observation.
    """
    if len(output) > 8000:
        return output[:4000] + "\n[output truncated]\n" + output[-4000:]
    return output


class ShellTool(SandboxTool):
    """Run Bash commands inside E2B."""

    @property
    def definition(self) -> ToolDefinition:
        scope: str = (
            "Files persist across calls."
            if self.session.stateful
            else "Each call starts with a fresh filesystem."
        )
        network: str = "Internet enabled." if self.session.internet else "No internet."
        return ToolDefinition(
            name="run_shell",
            description=(
                "Run Bash inside E2B for up to 20 seconds. Each command starts "
                f"a new shell. {scope} {network} Returns exit code, stdout and stderr."
            ),
            parameters={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        )

    def execute(self, command: str) -> str:
        """Run one command in a fresh Bash process.

        Args:
            command: Bash script to execute in the sandbox.

        Returns:
            Bounded command output with exit status.

        Raises:
            ValueError: If the command or E2B credentials are missing.
        """
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Provide a non-empty Bash command.")
        sandbox: Sandbox
        result: CommandResult[str]
        with self.session.acquire() as sandbox:
            try:
                result = sandbox.commands.run(
                    "bash -c " + shlex.quote(command), timeout=20
                )
            except CommandExitException as error:
                result = error
        parts: list[str] = [f"Exit code: {result.exit_code}"]
        if result.stdout:
            parts.append(result.stdout.rstrip())
        if result.stderr:
            parts.append("stderr: " + result.stderr.rstrip())
        return _bounded("\n".join(parts))
