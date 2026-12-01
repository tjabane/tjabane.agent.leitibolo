"""Verify factory configuration and client cleanup without hosted inference."""

import io
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.prompts import GAIA_PROMPT

from agent_harness.agent.agent import Agent
from agent_harness.tools import WebSearchTool


class AgentFactoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_cache_is_shared_across_agent_instances(self) -> None:
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        directory: str
        send: Mock
        agent: Agent
        tool: WebSearchTool
        _attempt: int
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            patch(
                "agent_harness.tools.web_search.urlopen",
                return_value=io.BytesIO(b'{"results": []}'),
            ) as send,
        ):
            for _attempt in range(2):
                async with create_agent(
                    ModelSettings("test/model"),
                    tool_names=["web_search"],
                    web_search_cache_path=Path(directory) / "search.sqlite3",
                ) as agent:
                    tool = agent.tools[0]
                    tool.execute(query="Moon")
            send.assert_called_once()
        self.assertEqual(client.__aexit__.await_count, 2)

    async def test_default_instructions_use_gaia_prompt(self):
        client = AsyncMock()
        client.__aenter__.return_value = client
        with patch("evals.agent_factory.HuggingFaceModelClient", return_value=client):
            async with create_agent(
                ModelSettings("test-model", token="hf-token"),
                tool_names=[],
            ) as agent:
                self.assertIs(agent.model_client, client)
                self.assertTrue(agent.instructions.startswith(GAIA_PROMPT + "\n\n"))
                self.assertIn("10 model turns", agent.instructions)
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
                    self.assertTrue(
                        agent.instructions.startswith("Custom instructions.\n\n")
                    )
                    self.assertIn("4 model turns", agent.instructions)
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
