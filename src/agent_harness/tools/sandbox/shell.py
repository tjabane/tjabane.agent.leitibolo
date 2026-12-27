"""Shell command execution tool backed by a sandbox session."""

import shlex
from typing import Any

from e2b import CommandExitException

from agent_harness.tools.base import ToolDefinition

from .base import SandboxTool, bounded_output


class ShellTool(SandboxTool):
    """Run Bash commands inside a sandbox session."""

    @property
    def definition(self) -> ToolDefinition:
        """Return the model-facing shell execution schema.

        Returns:
            Tool definition for ``run_shell``.
        """
        scope: str = (
            "Files persist across calls."
            if self.session.stateful
            else "Each call starts with a fresh filesystem."
        )
        network: str = "Internet enabled." if self.session.internet else "No internet."
        return ToolDefinition(
            name="run_shell",
            description=(
                "Run Bash inside a sandbox for up to 20 seconds. Each command starts "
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
            ValueError: If the command or sandbox credentials are missing.
        """
        if not isinstance(command, str) or not command.strip():
            raise ValueError("Provide a non-empty Bash command.")
        sandbox: Any
        result: Any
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
        return bounded_output("\n".join(parts))
