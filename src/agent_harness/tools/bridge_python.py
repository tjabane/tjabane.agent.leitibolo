"""Host web tool bridge over sandbox stdout and temporary reply files."""

import json
from dataclasses import replace
from typing import Any
from uuid import uuid4

from e2b_code_interpreter import Execution, OutputMessage, Sandbox

from agent_harness.agent.context import ACTIVE_CALL, Context
from agent_harness.agent.messages import ToolCall, ToolResult
from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.library.result import Err, Ok
from agent_harness.tools.python_runner import PythonTool
from agent_harness.tools.sandbox import BaseSandboxSession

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

def web_browse(url: str) -> dict:
    return _host_web("web_browse", dict(url=url))
"""


class BridgePythonTool(PythonTool):
    """Run Python with host-bridged web tools, keeping credentials on the host."""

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
        base: ToolDefinition = super().definition
        return replace(
            base,
            description=base.description
            + " Built-ins: web_search(query, max_results=5) and web_browse(url) "
            "return dictionaries.",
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

    def _run(self, sandbox: Sandbox, code: str) -> Execution:
        """Answer streamed requests while the same Python cell is running.

        Args:
            sandbox: Task-specific sandbox instance.
            code: Model-supplied Python.

        Returns:
            Execution with protocol lines removed from stdout.
        """
        marker: str = "WEB_" + uuid4().hex
        pending: str = ""

        def receive(chunk: OutputMessage) -> None:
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
                    or name not in ("web_search", "web_browse")
                    or not isinstance(args, dict)
                ):
                    continue
                reply: dict[str, Any] = self._dispatch(name, args)
                sandbox.files.write(f"/tmp/{key}.json", json.dumps(reply))

        execution: Execution = sandbox.run_code(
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
