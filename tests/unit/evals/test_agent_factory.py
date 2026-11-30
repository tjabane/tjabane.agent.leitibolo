"""Verify factory configuration and client cleanup without hosted inference."""

import unittest
from unittest.mock import AsyncMock, patch

from evals.agent_factory import create_agent
from evals.prompts import GAIA_PROMPT

from agent_harness.config import ModelSettings


class AgentFactoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_instructions_use_gaia_prompt(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        with patch("evals.agent_factory.HuggingFaceModelClient", return_value=client):
            async with create_agent(
                ModelSettings("test-model", token="hf-token"),
                tool_names=[],
            ) as agent:
                self.assertIs(agent.model_client, client)
                self.assertEqual(agent.instructions, GAIA_PROMPT)
        client.__aexit__.assert_awaited_once()

    async def test_configures_agent_and_closes_client_after_caller_error(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        settings = ModelSettings("test/model", provider="test", token="private")
        with patch(
            "evals.agent_factory.HuggingFaceModelClient", return_value=client
        ) as model_client:
            with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
                async with create_agent(
                    settings,
                    instructions="Custom instructions.",
                    tool_names=["math", "math"],
                    max_iterations=4,
                    max_tokens=512,
                ) as agent:
                    self.assertIs(agent.model_client, client)
                    self.assertEqual(agent.instructions, "Custom instructions.")
                    self.assertEqual(agent.max_iterations, 4)
                    self.assertEqual([t.definition.name for t in agent.tools], ["math"])
                    raise RuntimeError("evaluation failed")
        model_client.assert_called_once_with(
            model="test/model", provider="test", token="private", max_tokens=512
        )
        client.__aexit__.assert_awaited_once()
        self.assertIs(client.__aexit__.await_args.args[0], RuntimeError)

    async def test_invalid_configuration_does_not_open_model_client(self):
        for options in (
            {"tool_names": ["unknown"]},
            {"max_iterations": 0},
            {"max_tokens": 0},
        ):
            with (
                self.subTest(options=options),
                patch("evals.agent_factory.HuggingFaceModelClient") as client,
            ):
                with self.assertRaises(ValueError):
                    async with create_agent(ModelSettings("test/model"), **options):
                        self.fail("Invalid configuration was accepted")
                client.assert_not_called()
