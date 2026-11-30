"""Development evaluation scoring, configuration, and saved run context."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.config import DevEvalConfig, ModelSettings
from agent_harness.dev_eval import resolve_dev_eval, run_dev_eval
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason


class DevEvalTests(unittest.IsolatedAsyncioTestCase):
    async def test_configured_search_and_math_tools_execute_during_eval(self) -> None:
        config = DevEvalConfig(
            name="tools",
            instructions="Search and calculate.",
            query="Question?",
            expected_answer="4",
            tools=["web_search", "math"],
        )
        client = AsyncMock(spec=ModelClient)
        client.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall("search", "web_search", {"query": "test facts"}),
                        ToolCall("calculate", "math", {"expression": "2 + 2"}),
                    ],
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])),
        ]
        with (
            patch(
                "agent_harness.dev_eval.WebSearchTool.execute", return_value="sources"
            ) as search,
            tempfile.TemporaryDirectory() as tmp,
        ):
            report, _ = await run_dev_eval(
                config, ModelSettings("test/model"), client, Path(tmp)
            )
        search.assert_called_once_with(query="test facts")
        request = client.generate.await_args_list[1].args[0]
        self.assertEqual([tool.name for tool in request.tools], ["web_search", "math"])
        self.assertEqual(
            request.messages[-2:],
            [ToolResult("search", Ok("sources")), ToolResult("calculate", Ok("4"))],
        )
        self.assertTrue(report["passed"])

    async def test_gaia_reference_is_used_for_scoring_but_not_model_input(self) -> None:
        config = DevEvalConfig(
            name="gaia-test", instructions="Answer the question.", task_id="test-task"
        )
        row = {
            "task_id": "test-task",
            "Question": "A synthetic marathon question?",
            "Final answer": "private-reference",
            "file_name": "",
        }
        client = AsyncMock(spec=ModelClient)
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("private-reference")])
        )
        with (
            patch("agent_harness.dev_eval.load_dataset", return_value=[row]) as load,
            tempfile.TemporaryDirectory() as tmp,
        ):
            report, _ = await run_dev_eval(
                config, ModelSettings("test/model"), client, Path(tmp)
            )
        load.assert_called_once_with(
            "gaia-benchmark/GAIA", "2023_level1", split="validation"
        )
        request = client.generate.await_args.args[0]
        self.assertEqual(request.messages, [UserMessage(row["Question"])])
        self.assertNotIn("private-reference", repr(request))
        self.assertTrue(report["passed"])
        self.assertEqual(report["config"]["task_id"], "test-task")

    async def test_scores_answers_and_preserves_error_context(self) -> None:
        config = DevEvalConfig(
            name="basic",
            instructions="Return a number.",
            query="Add 2 and 2.",
            expected_answer="4",
        )
        cases = [
            (Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage(" 4\n")])), "passed"),
            (Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("5")])), "failed"),
            (Err("TimeoutError: Timed out"), "error"),
        ]
        for response, expected_status in cases:
            with (
                self.subTest(status=expected_status),
                tempfile.TemporaryDirectory() as tmp,
            ):
                client = AsyncMock(spec=ModelClient)
                client.generate.return_value = response
                settings = ModelSettings(model="test/model", token="private-test-token")

                report, path = await run_dev_eval(config, settings, client, Path(tmp))

                self.assertEqual(report["status"], expected_status)
                self.assertEqual(report["passed"], expected_status == "passed")
                saved = path.read_text(encoding="utf-8")
                self.assertEqual(
                    json.loads(saved), json.loads(json.dumps(report, default=str))
                )
                self.assertNotIn("private-test-token", saved)
                self.assertEqual(path.parent.name, report["run_id"])
                self.assertEqual(
                    report["events"][0]["message"]["content"], config.query
                )
                request = client.generate.await_args.args[0]
                self.assertEqual(request.instructions, config.instructions)
                self.assertEqual(request.messages, [UserMessage(config.query)])
                self.assertEqual(request.tools, [])
                if expected_status == "error":
                    self.assertEqual(report["error"], "TimeoutError: Timed out")
                    self.assertIsNone(report["answer"])
                    self.assertEqual(len(report["events"]), 1)


class DevEvalConfigTests(unittest.TestCase):
    def test_marathon_config_selects_gaia_task_without_embedded_reference(self) -> None:
        root = Path(__file__).resolve().parents[2]
        config = DevEvalConfig.load(root / "evals/dev/marathon.yaml")
        self.assertEqual(config.task_id, "e1fc63a2-da7a-432f-be78-7c4a95598703")
        self.assertEqual(config.query, "")
        self.assertEqual(config.expected_answer, "")

    def test_gaia_resolver_rejects_missing_tasks_and_unsupported_attachments(
        self,
    ) -> None:
        config = DevEvalConfig(name="test", instructions="Answer.", task_id="test-task")
        for rows, message in [
            ([], "was not found"),
            ([{"task_id": "test-task", "file_name": "attachment.pdf"}], "attachments"),
            ([{"task_id": "test-task", "Question": "Question?"}], "reference answer"),
        ]:
            with (
                self.subTest(message=message),
                patch("agent_harness.dev_eval.load_dataset", return_value=rows),
                self.assertRaisesRegex(ValueError, message),
            ):
                resolve_dev_eval(config)

    def test_loads_basic_evaluation(self) -> None:
        root = Path(__file__).resolve().parents[2]
        config = DevEvalConfig.load(root / "evals/dev/basic.yaml")
        self.assertEqual(config.query, "What is 2 + 2?")
        self.assertEqual(config.expected_answer, "4")

    def test_rejects_invalid_config_before_running(self) -> None:
        base = (
            'name: basic\ninstructions: Answer.\nquery: Test?\nexpected_answer: "4"\n'
        )
        invalid = [
            "[]",
            "name: [",
            base + "max_tokens: 0\n",
            base + "max_iterations: true\n",
            base + "unknown_setting: 1\n",
            base.replace('expected_answer: "4"', "expected_answer: 4"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.yaml"
            for text in invalid:
                with self.subTest(config=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        DevEvalConfig.load(path)

    def test_model_settings_read_environment_without_exposing_token(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MODEL_NAME": "test/model",
                "HF_TOKEN": "private-test-token",
                "MODEL_PROVIDER": "auto",
            },
            clear=True,
        ):
            settings = ModelSettings.from_env()
        self.assertEqual(settings.model, "test/model")
        self.assertEqual(settings.token, "private-test-token")
        self.assertNotIn("private-test-token", repr(settings))

    def test_missing_model_has_actionable_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "Set MODEL_NAME"):
                ModelSettings.from_env()

    def test_eval_model_is_used_when_environment_has_no_model(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = ModelSettings.from_env("meta-models/Muse-Glimmer-30B")
        self.assertEqual(settings.model, "meta-models/Muse-Glimmer-30B")

    def test_environment_model_overrides_eval_model(self) -> None:
        with patch.dict(os.environ, {"MODEL_NAME": "test/override"}, clear=True):
            settings = ModelSettings.from_env("meta-models/Muse-Glimmer-30B")
        self.assertEqual(settings.model, "test/override")


if __name__ == "__main__":
    unittest.main()
