"""Configuration validation and model settings from the environment."""

import os
import unittest
from unittest.mock import patch

from evals.config import ModelSettings

from agent_harness.llm import ReasoningEffort


class ConfigTests(unittest.TestCase):
    def test_effort_precedence_and_validation(self) -> None:
        with patch.dict(os.environ, {"MODEL_NAME": "test"}, clear=True):
            self.assertIsNone(ModelSettings.from_env().reasoning_effort)
            os.environ["MODEL_REASONING_EFFORT"] = " HIGH "
            self.assertIs(
                ModelSettings.from_env().reasoning_effort, ReasoningEffort.HIGH
            )
            os.environ["MODEL_REASONING_EFFORT"] = "invalid"
            with self.assertRaisesRegex(ValueError, "MODEL_REASONING_EFFORT"):
                ModelSettings.from_env()
            settings: ModelSettings = ModelSettings.from_env(
                reasoning_effort=ReasoningEffort.NONE
            )
            self.assertIs(settings.reasoning_effort, ReasoningEffort.NONE)

    def test_openai_agent_uses_openai_key(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MODEL_NAME": "gpt-5-mini",
                "MODEL_PROVIDER": "openai",
                "HF_TOKEN": "hf-private",
                "OPENAI_API_KEY": "openai-private",
            },
            clear=True,
        ):
            settings: ModelSettings = ModelSettings.from_env()
        self.assertEqual(settings.model, "gpt-5-mini")
        self.assertEqual(settings.provider, "openai")
        self.assertEqual(settings.token, "openai-private")
        self.assertNotIn("openai-private", repr(settings))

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
