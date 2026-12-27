"""Python execution tools for E2B and local sandboxes, with optional host web bridge."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_harness.core.context import ACTIVE_CALL, Context
from agent_harness.core.messages import ToolCall, ToolResult
from agent_harness.library.result import Err, Ok
from agent_harness.tools.base import Tool, ToolDefinition

from .base import BaseSandboxSession, SandboxTool, bounded_output

_HELPERS: str = r"""
def _host_web(name: str, arguments: dict) -> dict:
    import json, os, time
    from pathlib import Path
    from uuid import uuid4
    key: str = uuid4().hex
    tmp_dir: str = os.environ.get("SANDBOX_TMP_DIR", "/tmp")
    path: Path = Path(tmp_dir) / (key + ".json")
    print("\n_MARKER_" + json.dumps([key, name, arguments]), flush=True)
    deadline: float = time.monotonic() + 40
    while time.monotonic() < deadline:
        try:
            reply: dict = json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            time.sleep(0.05)
            continue
        path.unlink()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["value"]
    raise TimeoutError("Host web request timed out")

def web_search(query: str, max_results: int = 5) -> dict:
    return _host_web("web_search", dict(query=query, max_results=max_results))
"""


class PythonTool(SandboxTool):
    """Run Python snippets inside a sandbox session."""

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
        """Return the model-facing Python execution schema.

        Returns:
            Tool definition for ``run_python``.
        """
        scope: str = (
            "Variables, imports, functions and files persist across calls "
            "for this question. "
            if self.session.stateful
            else "Each call starts fresh. Include all inputs and imports. "
        )
        network: str = (
            "Internet access enabled (fetch and parse webpages, APIs, or files "
            "with requests, BeautifulSoup, or urllib)."
            if self.session.internet
            else "No internet."
        )
        return ToolDefinition(
            name="run_python",
            description=(
                f"Run Python in a sandbox for up to {self.timeout_seconds} seconds. "
                f"{scope}{network} No local project files. "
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
            ValueError: If the source or sandbox credentials are missing.
        """
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Provide non-empty Python code.")
        sandbox: Any
        with self.session.acquire() as sandbox:
            execution: Any = self._run(sandbox, code)

        parts: list[str] = ["".join(execution.logs.stdout).rstrip()]
        if execution.logs.stderr:
            parts.append("stderr: " + "".join(execution.logs.stderr).rstrip())
        result: Any
        for result in execution.results:
            if result.text:
                parts.append(result.text)
        if execution.error:
            parts.append(f"{execution.error.name}: {execution.error.value}")
        output: str = "\n".join(filter(None, parts))
        return bounded_output(output or "No text output.")

    def _run(self, sandbox: Any, code: str) -> Any:
        """Execute code against an acquired sandbox handle.

        Args:
            sandbox: Active sandbox object from ``session.acquire()``.
            code: Python source to execute.

        Returns:
            Execution object with ``logs``, ``results``, and ``error``.
        """
        return sandbox.run_code(code, timeout=self.timeout_seconds)


class BridgePythonTool(PythonTool):
    """Run Python with host-bridged web search, keeping credentials on the host."""

    timeout_seconds: int = 60

    def __init__(self, session: BaseSandboxSession, tools: dict[str, Tool]) -> None:
        """Connect the task's sandbox to synchronous host web tools.

        Args:
            session: Persistent sandbox session shared with attachment staging.
            tools: Host tools with cache and audit policy already applied.
        """
        super().__init__(session=session)
        self._tools: dict[str, Tool] = tools

    @property
    def definition(self) -> ToolDefinition:
        """Return the bridged Python tool schema.

        Returns:
            Tool definition documenting the bridged ``web_search`` helper.
        """
        base: ToolDefinition = super().definition
        return replace(
            base,
            description=base.description
            + " Built-in: web_search(query, max_results=5) returns a dictionary.",
        )

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Trace a child call without adding its messages to model requests.

        Args:
            name: Allowed web tool name.
            args: JSON arguments from the sandbox.

        Returns:
            Parsed observation or an error without provider exception details.
        """
        active: tuple[Context, str] | None = ACTIVE_CALL.get()
        call: ToolCall = ToolCall(uuid4().hex, name, args)
        if active:
            active[0].add_event(call, parent_call_id=active[1])
        result: ToolResult
        reply: dict[str, Any]
        try:
            raw: Any = self._tools[name].execute(**args)
            reply = {"value": json.loads(raw)}
            result = ToolResult(call.call_id, Ok(value=raw))
        except Exception as exc:
            error: str = f"{name} failed ({type(exc).__name__})"
            reply = {"error": error}
            result = ToolResult(call.call_id, Err(error=error))
        if active:
            active[0].add_event(result, parent_call_id=active[1])
        return reply

    def _run(self, sandbox: Any, code: str) -> Any:
        """Answer streamed requests while the same Python cell is running.

        Args:
            sandbox: Task-specific sandbox instance.
            code: Model-supplied Python.

        Returns:
            Execution with protocol lines removed from stdout.
        """
        marker: str = "WEB_" + uuid4().hex
        pending: str = ""

        def receive(chunk: Any) -> None:
            nonlocal pending
            pending += chunk.line
            line: str
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                if not line.startswith(marker):
                    continue
                key: str
                name: str
                args: dict[str, Any]
                try:
                    key, name, args = json.loads(line[len(marker) :])
                except (ValueError, TypeError):
                    continue
                if (
                    not isinstance(key, str)
                    or len(key) != 32
                    or any(c not in "0123456789abcdef" for c in key)
                    or name != "web_search"
                    or not isinstance(args, dict)
                ):
                    continue
                reply: dict[str, Any] = self._dispatch(name, args)
                sandbox.files.write(f"/tmp/{key}.json", json.dumps(reply))

        execution: Any = sandbox.run_code(
            _HELPERS.replace("_MARKER_", marker) + "\n" + code,
            on_stdout=receive,
            timeout=self.timeout_seconds,
        )
        execution.logs.stdout[:] = [
            line
            for line in "".join(execution.logs.stdout).splitlines(True)
            if not line.startswith(marker)
        ]
        return execution
