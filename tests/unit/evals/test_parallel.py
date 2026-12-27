"""Check bounded execution, task isolation, ordering, and cancellation offline."""

import asyncio
import unittest
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, TypeAlias
from unittest.mock import AsyncMock, Mock, patch

from evals.evaluator import EvalResult, evaluate
from evals.gaia import GaiaTask
from evals.metrics import AnswerMatchMetric

from agent_harness.agent import ToolLoopAgent as Agent
from agent_harness.agent.messages import ModelMessage, UserMessage
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason

Handler: TypeAlias = Callable[[int, int], Awaitable[Result[ModelResponse, str]]]


def task(index: int, reference: str | None = None) -> GaiaTask:
    """Create a task, intentionally reusing IDs to exercise index-based tracking.

    Args:
        index: Question value identifying an execution.
        reference: Optional reference to enable offline grading.

    Returns:
        An attachment-free synthetic task.
    """
    return GaiaTask("repeated-id", str(index), 1, reference, "", "", None)


def answer(index: int) -> Ok[ModelResponse]:
    """Build an offline model answer.

    Args:
        index: Number to return as text.

    Returns:
        A completed response.
    """
    return Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage(str(index))]))


class Harness:
    """Own distinct fake model clients and track their lifetimes and requests."""

    def __init__(self, handler: Handler) -> None:
        self.handler: Handler = handler
        self.clients: list[AsyncMock] = []
        self.closed: set[int] = set()
        self.requests: list[ModelRequest] = []

    @asynccontextmanager
    async def factory(self) -> AsyncIterator[Agent]:
        """Yield an independent worker agent and record closure.

        Yields:
            An agent with a distinct model client.
        """
        worker_id: int = len(self.clients)
        client: AsyncMock = AsyncMock(spec=ModelClient)
        self.clients.append(client)

        async def generate(request: ModelRequest) -> Result[ModelResponse, str]:
            self.requests.append(request)
            return await self.handler(worker_id, int(request.messages[0].content))

        client.generate.side_effect = generate
        try:
            yield Agent("Answer.", client, tools=[])
        finally:
            self.closed.add(worker_id)


class ParallelEvaluationTests(unittest.IsolatedAsyncioTestCase):
    """Use synchronization events instead of timing assumptions to prove overlap."""

    async def test_bound_overlap_order_and_independent_contexts(self) -> None:
        gates: list[asyncio.Event] = [asyncio.Event() for _ in range(4)]
        started: asyncio.Queue[int] = asyncio.Queue()
        completed: list[int] = []
        active: int = 0
        maximum: int = 0

        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            nonlocal active, maximum
            active += 1
            maximum = max(maximum, active)
            started.put_nowait(index)
            try:
                await gates[index].wait()
                return answer(index)
            finally:
                active -= 1

        def record(index: int, result: EvalResult) -> None:
            completed.append(index)

        harness: Harness = Harness(handle)
        pending: asyncio.Task[list[EvalResult]] = asyncio.create_task(
            evaluate(
                [task(index) for index in range(4)],
                agent_factory=harness.factory,
                concurrency=2,
                on_task_complete=record,
            )
        )
        try:
            self.assertEqual(await asyncio.wait_for(started.get(), 2), 0)
            self.assertEqual(await asyncio.wait_for(started.get(), 2), 1)
            self.assertEqual(maximum, 2)
            self.assertEqual(len(harness.clients), 2)
            gates[1].set()
            self.assertEqual(await asyncio.wait_for(started.get(), 2), 2)
            gates[2].set()
            self.assertEqual(await asyncio.wait_for(started.get(), 2), 3)
            gates[3].set()
            gates[0].set()
            results: list[EvalResult] = await asyncio.wait_for(pending, 2)
        finally:
            gate: asyncio.Event
            for gate in gates:
                gate.set()
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        self.assertEqual([result.answer for result in results], ["0", "1", "2", "3"])
        self.assertEqual(completed, [1, 2, 3, 0])
        self.assertEqual(
            len({result.agent_result.context.run_id for result in results}), 4
        )
        self.assertEqual(harness.closed, {0, 1})
        self.assertTrue(all(len(request.messages) == 1 for request in harness.requests))
        self.assertTrue(
            all(
                isinstance(request.messages[0], UserMessage)
                for request in harness.requests
            )
        )

    async def test_task_errors_do_not_stop_other_tasks(self) -> None:
        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            if index == 0:
                return Err("provider failed")
            if index == 1:
                raise RuntimeError("connection failed")
            return answer(index)

        harness: Harness = Harness(handle)
        results: list[EvalResult] = await evaluate(
            [task(index) for index in range(3)],
            agent_factory=harness.factory,
            concurrency=2,
        )
        self.assertEqual(results[0].error, "provider failed")
        self.assertEqual(results[1].error, "RuntimeError: connection failed")
        self.assertEqual(results[2].answer, "2")
        self.assertEqual(harness.closed, {0, 1})

    async def test_cancellation_closes_all_workers(self) -> None:
        started: asyncio.Queue[int] = asyncio.Queue()
        cancelled: set[int] = set()

        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            started.put_nowait(worker)
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.add(worker)
            return answer(index)

        harness: Harness = Harness(handle)
        pending: asyncio.Task[list[EvalResult]] = asyncio.create_task(
            evaluate(
                [task(index) for index in range(4)],
                agent_factory=harness.factory,
                concurrency=2,
            )
        )
        try:
            await asyncio.wait_for(started.get(), 2)
            await asyncio.wait_for(started.get(), 2)
        finally:
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        self.assertEqual(cancelled, {0, 1})
        self.assertEqual(harness.closed, {0, 1})
        self.assertEqual(len(harness.requests), 2)

    async def test_worker_startup_failure_cancels_and_closes_other_worker(self) -> None:
        started: asyncio.Event = asyncio.Event()
        opened: int = 0

        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            started.set()
            await asyncio.Event().wait()
            return answer(index)

        harness: Harness = Harness(handle)

        @asynccontextmanager
        async def factory() -> AsyncIterator[Agent]:
            nonlocal opened
            worker_id: int = opened
            opened += 1
            if worker_id == 1:
                await started.wait()
                raise ValueError("startup failed")
            agent: Agent
            async with harness.factory() as agent:
                yield agent

        with self.assertRaisesRegex(ValueError, "startup failed"):
            await asyncio.wait_for(
                evaluate([task(0), task(1)], agent_factory=factory, concurrency=2), 2
            )
        self.assertEqual(harness.closed, {0})

    async def test_default_execution_reuses_one_worker_sequentially(self) -> None:
        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            return answer(index)

        harness: Harness = Harness(handle)
        results: list[EvalResult] = await evaluate(
            [task(0), task(1)], agent_factory=harness.factory
        )
        self.assertEqual([result.answer for result in results], ["0", "1"])
        self.assertEqual(len(harness.clients), 1)
        self.assertEqual(harness.closed, {0})

    async def test_invalid_limits_and_agent_selection_fail_before_opening(self) -> None:
        factory: Mock = Mock()
        options: dict[str, Any]
        for options in (
            {"concurrency": 0},
            {"concurrency": True},
            {"grading_concurrency": -1},
            {"grading_concurrency": 1.5},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                await evaluate([task(0)], agent_factory=factory, **options)
        factory.assert_not_called()
        agent: Agent = Agent("", AsyncMock(spec=ModelClient), [])
        with self.assertRaisesRegex(ValueError, "agent_factory"):
            await evaluate([task(0)], agent, concurrency=2)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            await evaluate([task(0)])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            await evaluate([task(0)], agent, agent_factory=factory)

    async def test_grading_concurrency_is_separate_from_agent_workers(self) -> None:
        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            return answer(index)

        judge: str | None
        for judge in (None, "test-judge"):
            harness: Harness = Harness(handle)
            baseline: Mock = Mock()
            baseline.name = "Answer Match"
            baseline.success = True
            baseline.error = None
            baseline.model_dump.return_value = {"name": "Answer Match", "score": 1.0}
            grade: Mock
            with (
                patch("evals.evaluator.semantic_correctness", return_value=Mock()),
                patch(
                    "evals.evaluator.deepeval_evaluate",
                    return_value=SimpleNamespace(
                        test_results=[
                            SimpleNamespace(
                                name="0:repeated-id", metrics_data=[baseline]
                            )
                        ]
                    ),
                ) as grade,
            ):
                results: list[EvalResult] = await evaluate(
                    [task(0, "0")],
                    agent_factory=harness.factory,
                    judge_model=judge,
                    grading_concurrency=3,
                )
            self.assertTrue(results[0].correct)
            self.assertEqual(len(harness.clients), 1)
            self.assertEqual(
                grade.call_args.kwargs["async_config"].run_async, judge is not None
            )
            self.assertEqual(grade.call_args.kwargs["async_config"].max_concurrent, 3)

    async def test_real_async_grading_keeps_baseline_and_optional_scores(self) -> None:
        class SemanticStub(AnswerMatchMetric):
            @property
            def __name__(self) -> str:
                return "Semantic Correctness"

        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            return answer(index)

        harness: Harness = Harness(handle)
        with patch("evals.evaluator.semantic_correctness", return_value=SemanticStub()):
            results: list[EvalResult] = await evaluate(
                [task(0, "0"), task(1, "999")],
                agent_factory=harness.factory,
                concurrency=2,
                judge_model="offline-judge",
                grading_concurrency=2,
            )
        self.assertEqual([result.correct for result in results], [True, False])
        result: EvalResult
        for result in results:
            self.assertIsNone(result.error)
            self.assertEqual(
                {metric["name"] for metric in result.metrics},
                {"Answer Match", "Semantic Correctness"},
            )

    async def test_checkpoint_failure_cancels_other_workers(self) -> None:
        second_started: asyncio.Event = asyncio.Event()

        async def handle(worker: int, index: int) -> Result[ModelResponse, str]:
            if index == 0:
                await second_started.wait()
                return answer(index)
            second_started.set()
            await asyncio.Event().wait()
            return answer(index)

        def failing_checkpoint(index: int, result: EvalResult) -> None:
            raise OSError("disk unavailable")

        harness: Harness = Harness(handle)
        with self.assertRaisesRegex(OSError, "disk unavailable"):
            await asyncio.wait_for(
                evaluate(
                    [task(0), task(1)],
                    agent_factory=harness.factory,
                    concurrency=2,
                    on_task_complete=failing_checkpoint,
                ),
                3,
            )
        self.assertEqual(harness.closed, {0, 1})
