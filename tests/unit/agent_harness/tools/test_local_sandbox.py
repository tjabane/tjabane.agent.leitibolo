"""Test LocalSandboxSession with PythonTool, BridgePythonTool, and staging."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from evals.bridge import BridgePythonTool

from agent_harness.tools import LocalSandboxSession, PythonTool
from agent_harness.tools.base import Tool, ToolDefinition


class _FakeWebTool(Tool):
    """Deterministic host web tool for testing BridgePythonTool locally."""

    def __init__(self, name: str, payload: dict[str, Any]) -> None:
        self._name: str = name
        self._payload: dict[str, Any] = payload
        self.calls: list[dict[str, Any]] = []

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self._name,
            description="Fake web tool.",
            parameters={"type": "object", "properties": {}},
        )

    def execute(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return json.dumps(self._payload)


class LocalSandboxSessionTests(unittest.TestCase):
    """Verify persistent state, streaming bridge calls, staging, and timeouts."""

    def test_stateful_python_persists_variables_and_evaluates_expressions(self) -> None:
        """Preserve variables across calls and return final expression repr."""
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        tool: PythonTool = PythonTool(session=session)
        try:
            first: str = tool.execute("x = 21\nprint('ready')")
            self.assertEqual(first, "ready")
            second: str = tool.execute("x * 2")
            self.assertEqual(second, "42")
            err: str = tool.execute("1 / 0")
            self.assertIn("ZeroDivisionError", err)
            # Worker stays alive and retains state after a caught exception.
            third: str = tool.execute("x + 1")
            self.assertEqual(third, "22")
        finally:
            session.close()

    def test_stateless_python_starts_fresh_every_call(self) -> None:
        """Discard variables between calls when stateful=False."""
        session: LocalSandboxSession = LocalSandboxSession(stateful=False)
        tool: PythonTool = PythonTool(session=session)
        self.assertEqual(tool.execute("y = 7\ny"), "7")
        second: str = tool.execute("y")
        self.assertIn("NameError", second)

    def test_stage_file_copies_locally_and_is_readable_in_python(self) -> None:
        """Stage a local file into the sandbox temp dir without E2B."""
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        tool: PythonTool = PythonTool(session=session)
        directory: str
        try:
            with TemporaryDirectory() as directory:
                src: Path = Path(directory) / "notes.txt"
                src.write_text("hello local sandbox", encoding="utf-8")
                staged: str = tool.stage_file(src)
                self.assertTrue(Path(staged).is_file())
                output: str = tool.execute(
                    f"from pathlib import Path\nPath({staged!r}).read_text()"
                )
                self.assertEqual(output, "'hello local sandbox'")
        finally:
            session.close()

    def test_bridge_python_tool_streams_host_web_calls_locally(self) -> None:
        """Invoke host web_search and web_browse from inside LocalSandboxSession."""
        search: _FakeWebTool = _FakeWebTool(
            "web_search", {"results": [{"title": "Hit", "url": "https://example.com"}]}
        )
        browse: _FakeWebTool = _FakeWebTool(
            "web_browse", {"title": "Page", "text": "body text"}
        )
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        bridge: BridgePythonTool = BridgePythonTool(
            session, {"web_search": search, "web_browse": browse}
        )
        try:
            output: str = bridge.execute(
                "res = web_search('gaia', max_results=2)\n"
                "page = web_browse(res['results'][0]['url'])\n"
                "print(page['text'])"
            )
            self.assertEqual(output.strip(), "body text")
            self.assertEqual(search.calls, [{"query": "gaia", "max_results": 2}])
            self.assertEqual(browse.calls, [{"url": "https://example.com"}])
        finally:
            session.close()

    def test_timeout_kills_hung_worker_and_recovers_on_next_call(self) -> None:
        """Enforce execution timeout and restart cleanly on subsequent calls."""
        session: LocalSandboxSession = LocalSandboxSession(stateful=True)
        tool: PythonTool = PythonTool(session=session)
        tool.timeout_seconds = 1
        try:
            timed_out: str = tool.execute("import time\ntime.sleep(5)")
            self.assertIn("TimeoutError", timed_out)
            recovered: str = tool.execute("10 + 5")
            self.assertEqual(recovered, "15")
        finally:
            session.close()
