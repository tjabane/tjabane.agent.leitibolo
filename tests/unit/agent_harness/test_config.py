"""Configuration validation and model settings from the environment."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_harness.config import DevEvalConfig, ModelSettings


class ConfigTests(unittest.TestCase):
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
