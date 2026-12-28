"""Exercise the evaluator with the real agent and an offline model client."""

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from evals.evaluator import evaluate, evaluate_task, extract_final_answer, score_answer
from evals.gaia import GaiaTask
from evals.metrics import AnswerMatchMetric

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ModelMessage, ToolCall, UserMessage
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.tools import GeminiMediaProvider, MediaTool


def task(**changes) -> GaiaTask:
    return GaiaTask.from_row(
        {
            "task_id": "synthetic",
            "Question": "What is 2 + 2?",
            "Level": "1",
            "Final answer": "4",
            "Annotator Metadata": {"Steps": "private solution"},
            **changes,
        }
    )


class EvaluatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_attachment_path_is_sent_without_reference_or_solution(
        self,
    ) -> None:
        directory: str
        with TemporaryDirectory() as directory:
            attachment: Path = Path(directory) / "clip.mp3"
            attachment.touch()
            self.agent.tools.append(MediaTool(GeminiMediaProvider()))
            self.client.generate.return_value = Ok(
                ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])
            )

            await evaluate_task(
                task(file_name=attachment.name, file_path=str(attachment)), self.agent
            )

            request: ModelRequest = self.client.generate.await_args.args[0]
            message: UserMessage = request.messages[0]
            self.assertIn(attachment.name, message.content)
            self.assertIn("Attached file (local path):", message.content)
            self.assertNotIn("private solution", message.content)
            self.assertNotIn("Final answer", message.content)

    async def test_scores_extracted_answer_and_preserves_raw_response(self):
        response = "Adding the two numbers gives four.\nFINAL ANSWER: **4**"
        self.client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage(response)])
        )
        result = await evaluate_task(task(), self.agent)
        self.assertTrue(result.correct)
        self.assertEqual(result.answer, "4")
        self.assertEqual(result.agent_result.result, Ok(response))
        self.assertEqual(result.metrics[0]["name"], "Answer Match")
        self.assertEqual(result.metrics[0]["score"], 1.0)
        self.assertIsNotNone(result.metrics[0]["reason"])
        self.assertEqual(
            result.agent_result.context.events[-1].message.content, response
        )

    def test_extracts_last_final_answer_or_falls_back_to_plain_response(self):
        self.assertEqual(
            extract_final_answer("FINAL ANSWER: 3\nCorrection\nfinal answer: **4**"),
            "4",
        )
        self.assertEqual(extract_final_answer(" 4\n"), "4")
        self.assertEqual(extract_final_answer("FINAL ANSWER: 1, 2, 3"), "1, 2, 3")
        self.assertEqual(extract_final_answer("FINAL ANSWER:"), "")

    def setUp(self) -> None:
        self.client = AsyncMock(spec=ModelClient)
        self.agent = Agent("Return only the answer.", self.client, tools=[])

    async def test_scores_runs_without_leaking_references_or_sharing_context(self):
        self.client.generate.side_effect = [
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage(" 4\n")])),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("5")])),
        ]
        results = await evaluate([task(), task(task_id="second")], self.agent)
        self.assertEqual([result.correct for result in results], [True, False])
        contexts = [result.agent_result.context for result in results]
        self.assertNotEqual(contexts[0].run_id, contexts[1].run_id)
        for call in self.client.generate.await_args_list:
            request = call.args[0]
            self.assertEqual(request.messages, [UserMessage("What is 2 + 2?")])
            self.assertNotIn("private solution", repr(request))

    async def test_continues_after_returned_errors_and_exceptions(self):
        self.client.generate.side_effect = [
            Err("Model unavailable"),
            RuntimeError("Connection lost"),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])),
        ]
        results = await evaluate([task(), task(), task()], self.agent)
        self.assertEqual(results[0].error, "Model unavailable")
        self.assertIsNotNone(results[0].agent_result)
        self.assertEqual(results[1].error, "RuntimeError: Connection lost")
        self.assertIsNone(results[1].agent_result)
        self.assertTrue(results[2].correct)

    async def test_attachment_tasks_do_not_make_model_requests(self):
        result = await evaluate_task(task(file_name="question.pdf"), self.agent)
        self.assertIsNone(result.correct)
        self.assertIn("Attachments", result.error)
        self.client.generate.assert_not_awaited()

    async def test_missing_references_remain_unscored(self):
        self.client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])
        )
        for reference in (None, "", "  "):
            result = await evaluate_task(
                task(**{"Final answer": reference}), self.agent
            )
            self.assertIsNone(result.correct)
            self.assertIsNone(result.error)
            self.assertIsNotNone(result.agent_result)

    async def test_cancellation_propagates(self):
        self.client.generate.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await evaluate_task(task(), self.agent)

    async def test_empty_selection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No GAIA tasks"):
            await evaluate([], self.agent)

    def test_scoring_preserves_meaningful_characters(self):
        self.assertTrue(score_answer(" 4\n", "4"))
        self.assertFalse(score_answer("-4", "4"))
        self.assertFalse(score_answer("1.7", "17"))
        self.assertTrue(score_answer("right", "Right"))
        self.assertTrue(score_answer(" New\tYork\n", "new york"))
        self.assertTrue(score_answer("A \u2227 B", "a\u2227b"))
        self.assertFalse(score_answer("1\u00a0000", "1000"))
        self.assertFalse(score_answer("17000", "17"))

    async def test_exports_tool_calls_and_keeps_judge_scores_separate(self):
        from evals.evaluator import to_test_case

        class SemanticStub(AnswerMatchMetric):
            @property
            def __name__(self):
                return "Semantic Correctness"

            def measure(self, *args, **kwargs):
                self.score = 1.0
                self.success = True
                self.reason = "Equivalent units."
                return self.score

        self.client.generate.side_effect = [
            Ok(ModelResponse(StopReason.TOOL_CALL, [ToolCall("c1", "missing", {})])),
            Ok(
                ModelResponse(
                    StopReason.COMPLETED,
                    [ModelMessage("17000 hours. FINAL ANSWER: 17000")],
                )
            ),
        ]
        with patch(
            "evals.evaluator.semantic_correctness", return_value=SemanticStub()
        ) as judge:
            result = (
                await evaluate(
                    [task(**{"Final answer": "17"})],
                    self.agent,
                    judge_model="test-judge",
                )
            )[0]
        judge.assert_called_once_with("test-judge")
        self.assertFalse(result.correct)
        semantic = next(
            m for m in result.metrics if m["name"] == "Semantic Correctness"
        )
        self.assertTrue(semantic["success"])
        case = to_test_case(result, 0)
        self.assertEqual(case.tools_called[0].name, "missing")
        self.assertEqual(
            case.tools_called[0].output, {"error": "ValueError: Unknown tool: missing"}
        )

    async def test_judge_failure_preserves_answer_and_baseline(self):
        class BrokenJudge(AnswerMatchMetric):
            @property
            def __name__(self):
                return "Semantic Correctness"

            def measure(self, *args, **kwargs):
                raise RuntimeError("Judge unavailable")

        self.client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])
        )
        with patch("evals.evaluator.semantic_correctness", return_value=BrokenJudge()):
            result = (await evaluate([task()], self.agent, judge_model="test"))[0]
        self.assertTrue(result.correct)
        self.assertEqual(result.answer, "4")
        self.assertIsNone(result.error)
        semantic = next(
            m for m in result.metrics if m["name"] == "Semantic Correctness"
        )
        self.assertIn("Judge unavailable", semantic["error"])
