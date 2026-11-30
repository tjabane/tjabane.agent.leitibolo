"""Development evaluation scoring, configuration, and saved run context."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from agent_harness.agent.messages import ModelMessage, UserMessage
from agent_harness.config import DevEvalConfig, ModelSettings
from agent_harness.dev_eval import run_dev_eval
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason


class DevEvalTests(unittest.IsolatedAsyncioTestCase):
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
