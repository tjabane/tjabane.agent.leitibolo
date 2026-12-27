"""Verify blocking tools overlap across agents and drain before cancellation."""

import asyncio
import threading
import unittest
from unittest.mock import AsyncMock

from agent_harness.agent import AgentResult
from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage, ToolCall, ToolResult
from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.library.result import Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason


class BlockingTool(Tool):
    """Coordinate blocking calls using a barrier or release event."""

    def __init__(
        self,
        *,
        barrier: threading.Barrier | None = None,
        entered: threading.Event | None = None,
        release: threading.Event | None = None,
    ) -> None:
        self.barrier: threading.Barrier | None = barrier
        self.entered: threading.Event | None = entered
        self.release: threading.Event | None = release
        self.thread_id: int | None = None

    @property
    def definition(self) -> ToolDefinition:
        """Return the offline tool schema."""
        return ToolDefinition(
            "blocking", "Offline synchronization tool", {"type": "object"}
        )

    def execute(self) -> str:
        """Block until another test participant arrives or releases the call.

        Returns:
            A successful tool result after synchronization.

        Raises:
            RuntimeError: If a release event times out.
            threading.BrokenBarrierError: If calls did not overlap.
        """
        self.thread_id = threading.get_ident()
        if self.entered is not None:
            self.entered.set()
        if self.barrier is not None:
            self.barrier.wait(timeout=3)
        if self.release is not None and not self.release.wait(timeout=3):
            raise RuntimeError("Release event timed out")
        return "done"


def model() -> AsyncMock:
    """Build an offline client that requests one tool before answering.

    Returns:
        A fake model client with two responses.
    """
    client: AsyncMock = AsyncMock(spec=ModelClient)
    client.generate.side_effect = [
        Ok(ModelResponse(StopReason.TOOL_CALL, [ToolCall("one", "blocking", {})])),
        Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("done")])),
    ]
    return client


class ToolConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    """Prove that tool calls run outside the loop and cancellation drains them."""

    async def test_blocking_tools_overlap_across_independent_agents(self) -> None:
        barrier: threading.Barrier = threading.Barrier(2)
        tools: list[BlockingTool] = [BlockingTool(barrier=barrier) for _ in range(2)]
        results: list[AgentResult] = await asyncio.wait_for(
            asyncio.gather(
                *(Agent("", model(), [tool]).run("question") for tool in tools)
            ),
            5,
        )
        result: AgentResult
        for result in results:
            outcomes: list[ToolResult] = [
                event.message
                for event in result.context.events
                if isinstance(event.message, ToolResult)
            ]
            self.assertEqual(outcomes[0].outcome, Ok("done"))
        self.assertTrue(all(tool.thread_id != threading.get_ident() for tool in tools))

    async def test_cancellation_waits_for_inflight_tool(self) -> None:
        entered: threading.Event = threading.Event()
        release: threading.Event = threading.Event()
        tool: BlockingTool = BlockingTool(entered=entered, release=release)
        client: AsyncMock = model()
        pending: asyncio.Task[AgentResult] = asyncio.create_task(
            Agent("", client, [tool]).run("question")
        )
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            pending.cancel()
            await asyncio.sleep(0)
            self.assertFalse(pending.done())
        finally:
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        client.generate.assert_awaited_once()
