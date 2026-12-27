"""Keep grader failures distinct from model/runtime failures and wrong answers."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from evals.evaluator import EvalResult, evaluate_task
from evals.gaia import GaiaTask
from evals.report import summarize_results

from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage
from agent_harness.library.result import Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason


class GradingFailureTests(unittest.IsolatedAsyncioTestCase):
    """Preserve valid execution outputs when the grading backend fails."""

    def setUp(self) -> None:
        self.client: AsyncMock = AsyncMock(spec=ModelClient)
        self.client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")])
        )
        self.agent: Agent = Agent("", self.client, [])
        self.task: GaiaTask = GaiaTask("test", "2+2?", 1, "4", "", "", None)

    async def test_backend_exception_preserves_answer_as_a_grading_error(self) -> None:
        with patch(
            "evals.evaluator.deepeval_evaluate",
            side_effect=RuntimeError("grader unavailable"),
        ):
            result: EvalResult = await evaluate_task(self.task, self.agent)
        self.assertEqual(result.answer, "4")
        self.assertIsNone(result.error)
        self.assertIsNone(result.correct)
        self.assertIn("grader unavailable", result.grading_error)
        self.assertIsNotNone(result.agent_result)

    async def test_missing_results_or_metrics_are_explicit_grading_errors(self) -> None:
        backend: SimpleNamespace
        for backend in (
            SimpleNamespace(test_results=[]),
            SimpleNamespace(
                test_results=[SimpleNamespace(name="0:test", metrics_data=[])]
            ),
        ):
            with (
                self.subTest(backend=backend),
                patch("evals.evaluator.deepeval_evaluate", return_value=backend),
            ):
                result: EvalResult = await evaluate_task(self.task, self.agent)
            self.assertIsNone(result.error)
            self.assertIsNotNone(result.grading_error)
            self.assertIsNone(result.correct)
            self.assertEqual(result.answer, "4")

    async def test_metric_error_is_not_a_runtime_error(self) -> None:
        metric: Mock = Mock()
        metric.name = "Answer Match"
        metric.error = "metric failed"
        metric.success = False
        metric.model_dump.return_value = {
            "name": "Answer Match",
            "error": "metric failed",
        }
        with patch(
            "evals.evaluator.deepeval_evaluate",
            return_value=SimpleNamespace(
                test_results=[SimpleNamespace(name="0:test", metrics_data=[metric])]
            ),
        ):
            result: EvalResult = await evaluate_task(self.task, self.agent)
        self.assertIsNone(result.error)
        self.assertEqual(result.grading_error, "metric failed")
        self.assertIsNone(result.correct)

    async def test_empty_marker_is_wrong_not_a_runtime_or_grading_failure(self) -> None:
        self.client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER:\n4")])
        )
        result: EvalResult = await evaluate_task(self.task, self.agent)
        self.assertEqual(result.answer, "")
        self.assertFalse(result.correct)
        self.assertIsNone(result.error)
        self.assertIsNone(result.grading_error)

    def test_summary_outcomes_are_exclusive(self) -> None:
        self.assertEqual(
            summarize_results(
                [
                    {"correct": True},
                    {"correct": False},
                    {"error": "runtime", "correct": None},
                    {"grading_error": "grading", "correct": None},
                    {"correct": None},
                ]
            ),
            {
                "total": 5,
                "correct": 1,
                "wrong": 1,
                "errors": 1,
                "grading_errors": 1,
                "unscored": 1,
            },
        )
