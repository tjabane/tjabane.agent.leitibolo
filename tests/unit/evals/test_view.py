"""Verify offline trace report generation and safe embedding of source text."""

import json
import unittest
from typing import Any

from evals.view import render_viewer


class TraceViewerTests(unittest.TestCase):
    """Check trace alignment and HTML data boundaries."""

    def setUp(self) -> None:
        self.report: dict[str, Any] = {
            "run_id": "run-one",
            "results": [
                {"task": {"task_id": "task"}, "context_run_id": "context-one"},
                {"task": {"task_id": "task"}, "context_run_id": None},
            ],
        }
        self.traces: dict[str, Any] = {
            "run_id": "run-one",
            "traces": [
                {"task_id": "task", "context_run_id": "context-one", "events": []},
                {"task_id": "task", "context_run_id": None, "events": None},
            ],
        }

    def test_repeated_tasks_and_missing_context_are_preserved(self) -> None:
        html: str = render_viewer(self.report, self.traces)
        encoded: str = html.split('<script id="trace-data" type="application/json">')[
            1
        ].split("</script>", 1)[0]
        payload: dict[str, Any] = json.loads(encoded)
        self.assertEqual(payload["report"], self.report)
        self.assertEqual(payload["traces"], self.traces)
        self.assertNotIn("/* VIEWER_SCRIPT */", html)
        self.assertNotIn("/* TRACE_DATA */", html)
        self.assertIn("safeUrl", html)

    def test_untrusted_source_cannot_close_script_element(self) -> None:
        attack: str = '</script><img src=x onerror="alert(1)"> & \u2028\u2029'
        self.report["results"][0]["answer"] = attack
        html: str = render_viewer(self.report, self.traces)
        encoded: str = html.split('<script id="trace-data" type="application/json">')[
            1
        ].split("</script>", 1)[0]
        self.assertNotIn(attack, html)
        self.assertNotIn("<", encoded)
        self.assertEqual(json.loads(encoded)["report"]["results"][0]["answer"], attack)

    def test_mismatched_run_and_task_records_are_rejected(self) -> None:
        self.traces["run_id"] = "other-run"
        with self.assertRaisesRegex(ValueError, "same run"):
            render_viewer(self.report, self.traces)
        self.traces["run_id"] = "run-one"
        self.traces["traces"][0]["context_run_id"] = "wrong-context"
        with self.assertRaisesRegex(ValueError, "context IDs"):
            render_viewer(self.report, self.traces)
        self.traces["traces"][0]["context_run_id"] = "context-one"
        self.traces["traces"][0]["task_id"] = "wrong-task"
        with self.assertRaisesRegex(ValueError, "task order"):
            render_viewer(self.report, self.traces)
        self.traces["traces"].clear()
        with self.assertRaisesRegex(ValueError, "same number"):
            render_viewer(self.report, self.traces)
