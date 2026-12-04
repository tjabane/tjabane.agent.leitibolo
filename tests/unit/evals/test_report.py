"""Verify persisted results and traces without external services."""

import json
import unittest
from tempfile import TemporaryDirectory

from evals.evaluator import EvalResult
from evals.gaia import GaiaTask
from evals.report import save_results
from evals.scoring import scoring_metadata

from agent_harness.agent.agent import AgentResult
from agent_harness.agent.context import Context
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.library.result import Err, Ok


class ReportTests(unittest.TestCase):
    def test_saves_ordered_trace_results_errors_and_distinct_runs(self):
        task = GaiaTask.from_row(
            {
                "task_id": "one",
                "Question": "Calculate π",
                "Level": 1,
                "Final answer": "3.14",
            }
        )
        context = Context()
        context.add_events(
            [
                UserMessage(task.question),
                ToolCall("call-1", "math", {"expression": "pi"}),
                ToolResult("call-1", Err("Unavailable")),
                ModelMessage("FINAL ANSWER: 3.14"),
            ]
        )
        results = [
            EvalResult(
                task,
                AgentResult(Ok("FINAL ANSWER: 3.14"), context),
                True,
                1.5,
                answer="3.14",
            ),
            EvalResult(task, None, None, 0.1, "Connection lost"),
            EvalResult(
                task,
                AgentResult(Err("Model failed"), context),
                None,
                0.2,
                "Model failed",
            ),
        ]
        with TemporaryDirectory() as directory:
            first = save_results(iter(results), directory, metadata={"model": "test"})
            second = save_results(results, directory)
            self.assertTrue((first / "trace.html").is_file())
            self.assertNotEqual(first, second)
            report = json.loads((first / "results.json").read_text(encoding="utf-8"))
            traces = json.loads((first / "traces.json").read_text(encoding="utf-8"))
        self.assertEqual(
            report["summary"],
            {
                "total": 3,
                "correct": 1,
                "wrong": 0,
                "errors": 2,
                "grading_errors": 0,
                "unscored": 0,
            },
        )
        self.assertEqual(report["results"][0]["task"]["question"], "Calculate π")
        self.assertEqual(
            report["results"][0]["agent_result"], {"value": "FINAL ANSWER: 3.14"}
        )
        self.assertEqual(
            report["results"][2]["agent_result"], {"error": "Model failed"}
        )
        self.assertEqual(traces["run_id"], report["run_id"])
        self.assertEqual(report["metadata"]["grading"], scoring_metadata())
        events = traces["traces"][0]["events"]
        self.assertEqual(
            [event["message"]["type"] for event in events],
            ["user_message", "tool_call", "tool_result", "model_message"],
        )
        self.assertEqual(events[2]["message"]["outcome"], {"error": "Unavailable"})
        self.assertEqual(
            events[0]["timestamp"], context.events[0].timestamp.isoformat()
        )
        self.assertEqual(events[0]["event_id"], context.events[0].event_id)
        self.assertIsNone(traces["traces"][1]["events"])
