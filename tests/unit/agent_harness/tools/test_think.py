"""Unit tests for the ThinkTool scratchpad."""

import unittest
from unittest.mock import AsyncMock

from agent_harness.agent import ReActAgent
from agent_harness.core.messages import ModelMessage, ToolCall
from agent_harness.library.result import Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason
from agent_harness.tools.planning import ThinkTool


class ThinkToolTests(unittest.IsolatedAsyncioTestCase):
    """Verify schema, thought recording, validation, and per-run resets."""

    def test_definition_and_recording(self) -> None:
        tool: ThinkTool = ThinkTool()
        self.assertEqual(tool.definition.name, "think")
        self.assertEqual(tool.definition.parameters["required"], ["thought"])
        self.assertEqual(tool.thoughts, ())

        first: str = tool.execute(thought="  Check units: thousands of hours.  ")
        second: str = tool.execute(thought="Verify 17000 / 1000 = 17.")
        self.assertEqual(first, "Thought recorded.")
        self.assertEqual(second, "Thought recorded.")
        self.assertEqual(
            tool.thoughts,
            (
                "Check units: thousands of hours.",
                "Verify 17000 / 1000 = 17.",
            ),
        )

        tool.reset()
        self.assertEqual(tool.thoughts, ())

    def test_rejects_invalid_arguments(self) -> None:
        tool: ThinkTool = ThinkTool()
        with self.assertRaises(TypeError):
            tool.execute()
        with self.assertRaises(TypeError):
            tool.execute(thought="ok", extra=True)
        with self.assertRaises(ValueError):
            tool.execute(thought="   ")
        with self.assertRaises(ValueError):
            tool.execute(thought=123)
        self.assertEqual(tool.thoughts, ())

    async def test_react_agent_resets_thoughts_between_runs(self) -> None:
        client: AsyncMock = AsyncMock(spec=ModelClient)
        client.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [ToolCall("c1", "think", {"thought": "First run check"})],
                )
            ),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("done 1")])),
            Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("done 2")])),
        ]
        tool: ThinkTool = ThinkTool()
        agent: ReActAgent = ReActAgent("Think before answering.", client, [tool])

        await agent.run("Question 1")
        self.assertEqual(tool.thoughts, ("First run check",))

        await agent.run("Question 2")
        self.assertEqual(tool.thoughts, ())
