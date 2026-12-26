"""Run GAIA tasks through an agent and score the answers."""

import asyncio
import json
from collections.abc import Callable, Iterable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Any, TypeAlias

from deepeval import evaluate as deepeval_evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from deepeval.test_case import ToolCall as EvalToolCall

from agent_harness.agent.agent import Agent, AgentResult
from agent_harness.agent.messages import ToolCall, ToolResult
from agent_harness.library.result import Err, Ok
from agent_harness.tools import DelegateTool, PythonTool, TodoTool

from .gaia import GaiaTask
from .metrics import AnswerMatchMetric, semantic_correctness
from .metrics import extract_final_answer as extract_final_answer
from .metrics import score_answer as score_answer
from .observations import CURRENT_TASK


@dataclass(frozen=True)
class EvalResult:
    task: GaiaTask
    agent_result: AgentResult | None
    correct: bool | None
    duration_seconds: float
    error: str | None = None
    answer: str | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    grading_error: str | None = None


AgentFactory: TypeAlias = Callable[[], AbstractAsyncContextManager[Agent]]
CompletionCallback: TypeAlias = Callable[[int, EvalResult], None]


async def _run_tasks(
    tasks: list[GaiaTask],
    agent: Agent | None,
    factory: AgentFactory | None,
    concurrency: int,
    on_complete: CompletionCallback | None,
) -> list[EvalResult]:
    """Execute a bounded pool with independent worker clients and ordered results.

    Args:
        tasks: Input tasks in report order.
        agent: Existing agent for a sequential run.
        factory: Creates an agent and client for each worker.
        concurrency: Maximum number of active task executions.
        on_complete: Synchronous callback invoked after each task execution.

    Returns:
        Completed results in input order, before grading.

    Raises:
        Exception: If worker setup, cleanup, or a completion callback fails.
        asyncio.CancelledError: If the caller cancels the evaluation.
    """
    queue: asyncio.Queue[tuple[int, GaiaTask]] = asyncio.Queue()
    index: int
    task: GaiaTask
    for index, task in enumerate(tasks):
        queue.put_nowait((index, task))
    results: list[EvalResult | None] = [None] * len(tasks)

    async def consume(worker_agent: Agent) -> None:
        """Run queued tasks using one worker's agent.

        Args:
            worker_agent: Agent whose context is renewed by each run.
        """
        index: int
        task: GaiaTask
        while True:
            try:
                index, task = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            CURRENT_TASK.set(task.task_id)
            result: EvalResult = await _run_task(task, worker_agent)
            results[index] = result
            if on_complete is not None:
                on_complete(index, result)

    async def worker() -> None:
        """Own one client for the lifetime of a worker's queued tasks."""
        if factory is None:
            assert agent is not None
            await consume(agent)
        else:
            worker_agent: Agent
            async with factory() as worker_agent:
                await consume(worker_agent)

    workers: list[asyncio.Task[None]] = [
        asyncio.create_task(worker()) for _ in range(min(concurrency, len(tasks)))
    ]
    try:
        await asyncio.gather(*workers)
    finally:
        worker_task: asyncio.Task[None]
        for worker_task in workers:
            if not worker_task.done():
                worker_task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    assert all(result is not None for result in results)
    return [result for result in results if result is not None]


async def _run_task(task: GaiaTask, agent: Agent) -> EvalResult:
    """Send the question and local attachment path; keep references for scoring."""
    tool: object
    for tool in agent.tools:
        if isinstance(tool, TodoTool):
            tool.reset()
    sandbox_tool: PythonTool | DelegateTool | None = next(
        (
            tool
            for tool in agent.tools
            if isinstance(tool, (PythonTool, DelegateTool))
            and tool.session is not None
            and tool.session.stateful
        ),
        None,
    )
    if (task.file_name or task.file_path) and sandbox_tool is None:
        attachment_tools: set[str] = {
            "file_reader",
            "media_reader",
            "audio_transcriber",
        }
        if not any(tool.definition.name in attachment_tools for tool in agent.tools):
            return EvalResult(
                task, None, None, 0.0, "Attachments require the file_reader tool."
            )

    started: float = perf_counter()
    try:
        query: str = task.question
        if task.file_name or task.file_path:
            if not task.file_path or not Path(task.file_path).is_file():
                raise FileNotFoundError(
                    f"Download the attachment and set file_path to its local path: "
                    f"{task.file_path or task.file_name}"
                )
            if sandbox_tool is not None:
                remote: str = await asyncio.to_thread(
                    sandbox_tool.stage_file, Path(task.file_path)
                )
                query += f"\n\nAttached file in the Python sandbox: {remote}"
            else:
                attachment: str = json.dumps(
                    {
                        "file_name": task.file_name,
                        "file_path": str(Path(task.file_path).resolve()),
                    },
                    ensure_ascii=False,
                )
                has_file_reader: bool = any(
                    tool.definition.name == "file_reader" for tool in agent.tools
                )
                hint: str = (
                    "\nUse the file_reader tool to inspect this attachment."
                    if has_file_reader
                    else "\nUse the appropriate attachment tool to inspect this file."
                )
                query += "\n\nAttached file (local path): " + attachment + hint
        run: AgentResult = await agent.run(query=query)
    except Exception as error:
        return EvalResult(
            task,
            None,
            None,
            perf_counter() - started,
            f"{type(error).__name__}: {error}",
        )
    finally:
        if sandbox_tool is not None:
            await asyncio.to_thread(sandbox_tool.close)
    duration = perf_counter() - started

    if isinstance(run.result, Err):
        return EvalResult(task, run, None, duration, run.result.error)

    answer = extract_final_answer(run.result.value)
    return EvalResult(task, run, None, duration, answer=answer)


def to_test_case(result: EvalResult, index: int) -> LLMTestCase:
    """Expose the agent response and recorded tool calls to DeepEval metrics."""
    run = result.agent_result
    if run is None or not isinstance(run.result, Ok):
        raise ValueError("A DeepEval test case requires a successful agent run.")
    outcomes = {
        event.message.call_id: event.message.outcome
        for event in run.context.events
        if isinstance(event.message, ToolResult)
    }
    tools = []
    for event in run.context.events:
        call = event.message
        if isinstance(call, ToolCall):
            outcome = outcomes.get(call.call_id)
            tools.append(
                EvalToolCall(
                    name=call.name,
                    input_parameters=call.arguments,
                    output=(
                        outcome.value
                        if isinstance(outcome, Ok)
                        else {"error": outcome.error}
                        if isinstance(outcome, Err)
                        else None
                    ),
                )
            )
    return LLMTestCase(
        name=f"{index}:{result.task.task_id}",
        input=result.task.question,
        actual_output=run.result.value,
        expected_output=result.task.final_answer,
        tools_called=tools,
        metadata={"task_id": result.task.task_id, "level": result.task.level},
    )


async def evaluate_task(task: GaiaTask, agent: Agent) -> EvalResult:
    """Run and grade one task using DeepEval's deterministic answer metric."""
    return (await evaluate([task], agent))[0]


async def evaluate(
    tasks: Iterable[GaiaTask],
    agent: Agent | None = None,
    *,
    judge_model: str | None = None,
    agent_factory: AgentFactory | None = None,
    concurrency: int = 1,
    grading_concurrency: int = 1,
    on_task_complete: CompletionCallback | None = None,
) -> list[EvalResult]:
    """Execute independent tasks with bounded concurrency, then grade responses.

    Args:
        tasks: Tasks to run in input order.
        agent: Existing agent, supported for sequential runs only.
        judge_model: Optional semantic grader, separate from answer matching.
        agent_factory: Creates and manages a fresh agent/client for each worker.
        concurrency: Maximum active task executions; defaults to sequential.
        grading_concurrency: DeepEval concurrency when using a semantic judge.
        on_task_complete: Called with the input index and ungraded execution result.

    Returns:
        Results in input order, including per-task errors and unscored answers.

    Raises:
        ValueError: If limits, agent selection, or task selection are invalid.
        Exception: If worker setup, cleanup, callbacks, or grading fail.
        asyncio.CancelledError: If the caller cancels the evaluation.
    """
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer.")
    if type(grading_concurrency) is not int or grading_concurrency < 1:
        raise ValueError("grading_concurrency must be a positive integer.")
    if (agent is None) == (agent_factory is None):
        raise ValueError("Supply exactly one of agent or agent_factory.")
    if concurrency > 1 and agent_factory is None:
        raise ValueError("Parallel evaluation requires an agent_factory.")
    selected: list[GaiaTask] = list(tasks)
    if not selected:
        raise ValueError("No GAIA tasks were supplied for evaluation.")
    metrics: list[BaseMetric] = [AnswerMatchMetric()]
    if judge_model:
        metrics.append(semantic_correctness(judge_model))
    results: list[EvalResult] = await _run_tasks(
        selected, agent, agent_factory, concurrency, on_task_complete
    )
    cases: dict[int, LLMTestCase] = {
        index: to_test_case(result, index)
        for index, result in enumerate(results)
        if result.error is None
        and result.task.final_answer is not None
        and result.task.final_answer.strip()
    }
    if not cases:
        return results

    def grade() -> Any:
        return deepeval_evaluate(
            test_cases=list(cases.values()),
            metrics=metrics,
            async_config=AsyncConfig(
                run_async=bool(judge_model and grading_concurrency > 1),
                max_concurrent=grading_concurrency,
            ),
            cache_config=CacheConfig(write_cache=False, use_cache=False),
            error_config=ErrorConfig(ignore_errors=True),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
        )

    try:
        graded: Any = await asyncio.to_thread(grade)
    except Exception as error:
        return [
            replace(result, grading_error=f"{type(error).__name__}: {error}")
            if index in cases
            else result
            for index, result in enumerate(results)
        ]
    by_name: dict[str, Any] = {result.name: result for result in graded.test_results}
    index: int
    case: LLMTestCase
    for index, case in cases.items():
        if case.name not in by_name:
            results[index] = replace(
                results[index],
                grading_error="DeepEval returned no result for this case.",
            )
            continue
        data: list[Any] = by_name[case.name].metrics_data or []
        baseline: Any = next(
            (metric for metric in data if metric.name == "Answer Match"), None
        )
        if baseline is None:
            results[index] = replace(
                results[index],
                grading_error="DeepEval returned no Answer Match metric.",
            )
            continue
        results[index] = replace(
            results[index],
            correct=baseline.success if baseline.error is None else None,
            grading_error=baseline.error,
            metrics=[metric.model_dump(mode="json") for metric in data],
        )
    return results
