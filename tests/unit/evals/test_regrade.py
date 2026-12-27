"""Prove offline regrades preserve sources, runtime failures, traces, and lineage."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from evals.evaluator import EvalResult
from evals.gaia import GaiaTask
from evals.regrade import regrade_report
from evals.report import save_results
from evals.scoring import scoring_metadata

from agent_harness.agent import AgentResult
from agent_harness.agent.context import Context
from agent_harness.agent.messages import ModelMessage
from agent_harness.library.result import Err, Ok


def result(
    response: str,
    reference: str | None,
    *,
    runtime_error: str | None = None,
) -> EvalResult:
    """Create a historical result without calling a model.

    Args:
        response: Saved raw response or unreturned candidate.
        reference: Benchmark reference.
        runtime_error: Optional runtime failure to preserve.

    Returns:
        A deliberately uncredited saved result.
    """
    task: GaiaTask = GaiaTask("test", "question", 1, reference, "", "", None)
    context: Context = Context()
    context.add_event(ModelMessage(response))
    run: AgentResult = AgentResult(
        Err(runtime_error) if runtime_error else Ok(response), context
    )
    return EvalResult(
        task,
        run,
        None if runtime_error else False,
        0.1,
        error=runtime_error,
        answer=None if runtime_error else response,
    )


class RegradeTests(unittest.TestCase):
    """Check new report scores without mutating or resurrecting original outcomes."""

    def test_regrades_raw_responses_preserving_sources_and_old_judgments(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            source: Path = save_results(
                [
                    result("FINAL ANSWER: human-oriented", "Human Oriented"),
                    result("FINAL ANSWER: 17.0", "17"),
                    result("FINAL ANSWER: 3", "3", runtime_error="Verifier rejected"),
                    result(
                        "FINAL ANSWER: 17\nNote: use FINAL ANSWER: in future.", "17"
                    ),
                    result("FINAL ANSWER:\n17", "17"),
                    result("FINAL ANSWER: 4", None),
                ],
                directory,
            )
            old_report: dict[str, Any] = json.loads(
                (source / "results.json").read_text(encoding="utf-8")
            )
            old_report["results"][0]["metrics"] = [
                {"name": "Semantic Correctness", "score": 0.1}
            ]
            old_report["metadata"]["judge_model"] = "historical-judge"
            (source / "results.json").write_text(
                json.dumps(old_report), encoding="utf-8"
            )
            original: bytes = (source / "results.json").read_bytes()
            original_traces: bytes = (source / "traces.json").read_bytes()
            with patch("agent_harness.agent.loop.ToolLoopAgent.run") as run:
                first: Path = regrade_report(source, directory)
                second: Path = regrade_report(source / "results.json", directory)
            run.assert_not_called()
            self.assertNotEqual(first, second)
            self.assertEqual((source / "results.json").read_bytes(), original)
            self.assertEqual((source / "traces.json").read_bytes(), original_traces)
            report: dict[str, Any] = json.loads(
                (first / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [row["correct"] for row in report["results"]],
                [True, True, None, True, False, None],
            )
            self.assertEqual(
                report["summary"],
                {
                    "total": 6,
                    "correct": 3,
                    "wrong": 1,
                    "errors": 1,
                    "grading_errors": 0,
                    "unscored": 1,
                },
            )
            self.assertEqual(report["metadata"]["grading"], scoring_metadata())
            self.assertIsNone(report["metadata"]["judge_model"])
            self.assertEqual(
                report["metadata"]["regrade"]["source_judge_model"], "historical-judge"
            )
            self.assertEqual(report["metadata"]["regrade"]["model_calls"], 0)
            self.assertEqual(
                report["metadata"]["regrade"]["source_sha256"],
                hashlib.sha256(original).hexdigest(),
            )
            self.assertFalse(report["results"][0]["source_grading"]["correct"])
            self.assertEqual(
                report["results"][0]["source_grading"]["metrics"][0]["name"],
                "Semantic Correctness",
            )
            self.assertEqual(report["results"][0]["metrics"][0]["name"], "Answer Match")
            self.assertEqual(report["results"][2]["error"], "Verifier rejected")
            traces: dict[str, Any] = json.loads(
                (first / "traces.json").read_text(encoding="utf-8")
            )
            self.assertEqual(traces["run_id"], report["run_id"])
            self.assertEqual(traces["traces"], json.loads(original_traces)["traces"])

    def test_missing_raw_response_is_a_grading_error(self) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            source: Path = save_results(
                [
                    EvalResult(
                        GaiaTask("test", "q", 1, "17", "", "", None),
                        None,
                        False,
                        0.1,
                        answer="17",
                    )
                ],
                directory,
            )
            destination: Path = regrade_report(source, directory)
            report: dict[str, Any] = json.loads(
                (destination / "results.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["summary"]["grading_errors"], 1)
            self.assertEqual(report["summary"]["errors"], 0)
            self.assertIsNone(report["results"][0]["correct"])
            self.assertIsNone(report["results"][0]["error"])
            self.assertIn("raw response", report["results"][0]["grading_error"])
