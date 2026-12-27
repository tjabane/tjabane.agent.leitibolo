"""Check durable execution checkpoints and ordered CLI reports offline."""

import argparse
import asyncio
import io
import json
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, patch

from evals.__main__ import run
from evals.config import ModelSettings
from evals.evaluator import EvalResult
from evals.gaia import GaiaTask

from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage
from agent_harness.library.result import Ok
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason


def arguments(directory: str, concurrency: int) -> argparse.Namespace:
    """Build CLI settings for an offline run.

    Args:
        directory: Destination for reports and checkpoints.
        concurrency: Requested worker count.

    Returns:
        Parsed argument equivalents.
    """
    return argparse.Namespace(
        model="test/model",
        tools=[],
        max_iterations=10,
        max_tokens=2048,
        judge_model=None,
        level=1,
        top_n=3,
        exclude_attachments=True,
        output_dir=directory,
        concurrency=concurrency,
        grading_concurrency=1,
    )


class ParallelCliTests(unittest.IsolatedAsyncioTestCase):
    """Exercise actual checkpoint serialization and result grading."""

    async def test_grading_failure_is_reported_separately_and_exits_nonzero(
        self,
    ) -> None:
        task: GaiaTask = GaiaTask("test", "q", 1, "4", "", "", None)
        result: EvalResult = EvalResult(
            task, None, None, 0.1, answer="4", grading_error="grader failed"
        )
        directory: str
        output: io.StringIO = io.StringIO()
        with (
            TemporaryDirectory() as directory,
            patch("evals.__main__.load_tasks", return_value=[task]),
            patch("evals.__main__.evaluate", return_value=[result]),
            patch.dict("os.environ", {"MODEL_REASONING_EFFORT": "high"}),
            redirect_stdout(output),
        ):
            self.assertEqual(await run(arguments(directory, 1)), 1)
            report_path: Path = next(Path(directory).glob("*/results.json"))
            report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["grading_errors"], 1)
            self.assertEqual(report["metadata"]["reasoning_effort"], "high")
            self.assertIsNone(report["metadata"]["token_usage"]["reasoning_tokens"])
            self.assertEqual(report["summary"]["errors"], 0)
            self.assertEqual(report["summary"]["wrong"], 0)
        self.assertIn("GRADING ERROR: test", output.getvalue())
        self.assertIn("runtime errors: 0; grading errors: 1", output.getvalue())

    async def test_checkpoint_before_grading_and_final_report_input_order(self) -> None:
        release: asyncio.Event = asyncio.Event()
        later_tasks_done: asyncio.Event = asyncio.Event()
        closed: list[int] = []
        clients: list[AsyncMock] = []
        tasks: list[GaiaTask] = [
            GaiaTask("repeated", str(index), 1, "4", "", "", None) for index in range(3)
        ]

        @asynccontextmanager
        async def factory(*args: Any, **kwargs: Any) -> AsyncIterator[Agent]:
            worker_id: int = len(clients)
            client: AsyncMock = AsyncMock(spec=ModelClient)
            clients.append(client)

            async def generate(request: ModelRequest) -> Ok[ModelResponse]:
                index: int = int(request.messages[0].content)
                if index == 0:
                    await release.wait()
                if index == 2:
                    later_tasks_done.set()
                return Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")]))

            client.generate.side_effect = generate
            try:
                yield Agent("Answer.", client, [])
            finally:
                closed.append(worker_id)

        directory: str
        with (
            TemporaryDirectory() as directory,
            patch("evals.__main__.load_tasks", return_value=tasks),
            patch("evals.__main__.create_agent", side_effect=factory),
            patch(
                "evals.__main__.ModelSettings.from_env",
                return_value=ModelSettings("test/model"),
            ),
            redirect_stdout(io.StringIO()),
        ):
            pending: asyncio.Task[int] = asyncio.create_task(
                run(arguments(directory, 2))
            )
            try:
                await asyncio.wait_for(later_tasks_done.wait(), 3)
                checkpoints: list[Path] = list(
                    Path(directory).glob("checkpoints-*/*/results.json")
                )
                self.assertEqual(len(checkpoints), 2)
                snapshots: list[dict[str, Any]] = [
                    json.loads(path.read_text(encoding="utf-8")) for path in checkpoints
                ]
                self.assertEqual(
                    sorted(row["metadata"]["task_index"] for row in snapshots), [1, 2]
                )
                self.assertTrue(
                    all(
                        row["metadata"]["stage"] == "agent_execution"
                        for row in snapshots
                    )
                )
                self.assertTrue(
                    all(row["results"][0]["correct"] is None for row in snapshots)
                )
                self.assertFalse(list(Path(directory).glob("*/results.json")))
                release.set()
                self.assertEqual(await asyncio.wait_for(pending, 5), 0)
            finally:
                release.set()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            report_path: Path = next(Path(directory).glob("*/results.json"))
            report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                [row["task"]["question"] for row in report["results"]], ["0", "1", "2"]
            )
            self.assertEqual(report["metadata"]["concurrency"], 2)
            self.assertEqual(report["summary"]["correct"], 3)
            trace: dict[str, Any] = json.loads(
                report_path.with_name("traces.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len({row["context_run_id"] for row in trace["traces"]}), 3)
        self.assertEqual(set(closed), {0, 1})

    async def test_cancellation_keeps_completed_checkpoint_and_closes_client(
        self,
    ) -> None:
        waiting: asyncio.Event = asyncio.Event()
        closed: asyncio.Event = asyncio.Event()
        client: AsyncMock = AsyncMock(spec=ModelClient)

        async def generate(request: ModelRequest) -> Ok[ModelResponse]:
            if request.messages[0].content == "1":
                waiting.set()
                await asyncio.Event().wait()
            return Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")]))

        client.generate.side_effect = generate

        @asynccontextmanager
        async def factory(*args: Any, **kwargs: Any) -> AsyncIterator[Agent]:
            try:
                yield Agent("Answer.", client, [])
            finally:
                closed.set()

        tasks: list[GaiaTask] = [
            GaiaTask(str(index), str(index), 1, "4", "", "", None) for index in range(2)
        ]
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch("evals.__main__.load_tasks", return_value=tasks),
            patch("evals.__main__.create_agent", side_effect=factory),
            patch(
                "evals.__main__.ModelSettings.from_env",
                return_value=ModelSettings("test/model"),
            ),
            redirect_stdout(io.StringIO()),
        ):
            pending: asyncio.Task[int] = asyncio.create_task(
                run(arguments(directory, 1))
            )
            try:
                await asyncio.wait_for(waiting.wait(), 3)
            finally:
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
            checkpoints: list[Path] = list(
                Path(directory).glob("checkpoints-*/*/results.json")
            )
            self.assertEqual(len(checkpoints), 1)
            report: dict[str, Any] = json.loads(
                checkpoints[0].read_text(encoding="utf-8")
            )
            self.assertEqual(report["metadata"]["task_index"], 0)
            self.assertEqual(report["results"][0]["answer"], "4")
            self.assertTrue(checkpoints[0].with_name("traces.json").exists())
            self.assertFalse(list(Path(directory).glob("*/results.json")))
            self.assertTrue(closed.is_set())
