"""Verify provider configuration and client cleanup without hosted inference."""

import io
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.prompts import GAIA_PROMPT

from agent_harness.agent import AgentResult
from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage
from agent_harness.library.result import Ok
from agent_harness.llm import ModelResponse, ReasoningEffort, StopReason
from agent_harness.tools import ExaSearchTool, WebSearchTool


class AgentFactoryTests(unittest.IsolatedAsyncioTestCase):
    """Check supported providers, cache reuse, completion, and resource lifetime."""

    async def test_exa_tool_uses_shared_cache(self) -> None:
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        directory: str
        agent: Agent
        send: Mock
        _attempt: int
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"EXA_API_KEY": "test-key"}),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            patch(
                "agent_harness.tools.exa_search.urlopen",
                return_value=io.BytesIO(b'{"results": []}'),
            ) as send,
        ):
            for _attempt in range(2):
                async with create_agent(
                    ModelSettings("test/model"),
                    tool_names=["exa_search"],
                    web_search_cache_path=Path(directory) / "search.sqlite3",
                ) as agent:
                    self.assertIsInstance(agent.tools[0], ExaSearchTool)
                    self.assertEqual(agent.tools[0].definition.name, "exa_search")
                    agent.tools[0].execute(query="Moon")
            send.assert_called_once()

    async def test_openai_agent_returns_answer_with_one_model_request(self) -> None:
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 3")])
        )
        constructor: Mock
        hf_constructor: Mock
        agent: Agent
        with (
            patch(
                "evals.agent_factory.OpenAIModelClient", return_value=client
            ) as constructor,
            patch("evals.agent_factory.HuggingFaceModelClient") as hf_constructor,
        ):
            async with create_agent(
                ModelSettings(
                    "gpt-5-mini",
                    provider="openai",
                    token="openai-private",
                    reasoning_effort=ReasoningEffort.HIGH,
                ),
                tool_names=[],
                max_tokens=8192,
            ) as agent:
                result: AgentResult = await agent.run("Which ball?")
                self.assertEqual(result.result, Ok("FINAL ANSWER: 3"))
                self.assertEqual(
                    result.context.events[-1].message, ModelMessage("FINAL ANSWER: 3")
                )
        constructor.assert_called_once_with(
            model="gpt-5-mini",
            token="openai-private",
            max_tokens=8192,
            reasoning_effort=ReasoningEffort.HIGH,
            usage=None,
        )
        hf_constructor.assert_not_called()
        client.generate.assert_awaited_once()
        client.__aexit__.assert_awaited_once()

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

    async def test_default_instructions_use_gaia_prompt(self) -> None:
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        agent: Agent
        with patch("evals.agent_factory.HuggingFaceModelClient", return_value=client):
            async with create_agent(
                ModelSettings("test-model"), tool_names=[]
            ) as agent:
                self.assertIs(agent.model_client, client)
                self.assertTrue(agent.instructions.startswith(GAIA_PROMPT + "\n\n"))
                self.assertIn("10 model turns", agent.instructions)
        client.__aexit__.assert_awaited_once()

    async def test_configures_agent_and_closes_client_after_caller_error(self) -> None:
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        settings: ModelSettings = ModelSettings("test/model", "test", "private")
        constructor: Mock
        agent: Agent
        with patch(
            "evals.agent_factory.HuggingFaceModelClient", return_value=client
        ) as constructor:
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
                        agent.instructions.startswith("Custom instructions.")
                    )
                    self.assertEqual(agent.max_iterations, 4)
                    self.assertEqual(
                        [tool.definition.name for tool in agent.tools], ["math"]
                    )
                    raise RuntimeError("evaluation failed")
        constructor.assert_called_once_with(
            model="test/model",
            provider="test",
            token="private",
            max_tokens=512,
            reasoning_effort=None,
            usage=None,
        )
        client.__aexit__.assert_awaited_once()
        self.assertIs(client.__aexit__.await_args.args[0], RuntimeError)

    async def test_invalid_configuration_does_not_open_model_client(self) -> None:
        options: dict[str, object]
        constructor: Mock
        for options in (
            {"tool_names": ["unknown"]},
            {"max_iterations": 0},
            {"max_tokens": 0},
        ):
            with (
                self.subTest(options=options),
                patch("evals.agent_factory.HuggingFaceModelClient") as constructor,
            ):
                with self.assertRaises(ValueError):
                    async with create_agent(ModelSettings("test/model"), **options):
                        self.fail("Invalid configuration was accepted")
                constructor.assert_not_called()
