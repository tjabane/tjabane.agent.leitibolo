"""Run GAIA tasks through an agent and score the answers."""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

from deepeval import evaluate as deepeval_evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
from deepeval.test_case import LLMTestCase
from deepeval.test_case import ToolCall as EvalToolCall

from agent_harness.agent.agent import Agent, AgentResult
from agent_harness.agent.messages import ToolCall, ToolResult
from agent_harness.library.result import Err, Ok

from .gaia import GaiaTask
from .metrics import AnswerMatchMetric, semantic_correctness
from .metrics import extract_final_answer as extract_final_answer
from .metrics import score_answer as score_answer


@dataclass(frozen=True)
class EvalResult:
    task: GaiaTask
    agent_result: AgentResult | None
    correct: bool | None
    duration_seconds: float
    error: str | None = None
    answer: str | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)


async def _run_task(task: GaiaTask, agent: Agent) -> EvalResult:
    """Send only the question to the agent; keep references for scoring."""
    if task.file_name or task.file_path:
        return EvalResult(task, None, None, 0.0, "Attachments are not supported yet.")

    started = perf_counter()
    try:
        run: AgentResult = await agent.run(query=task.question)
    except Exception as error:
        return EvalResult(
            task,
            None,
            None,
            perf_counter() - started,
            f"{type(error).__name__}: {error}",
        )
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
    tasks: Iterable[GaiaTask], agent: Agent, *, judge_model: str | None = None
) -> list[EvalResult]:
    """Execute tasks sequentially, then grade the successful responses in DeepEval.

    Agent errors and missing references retain their context and remain unscored.
    Optional semantic grading is reported separately from answer-match correctness.
    """
    metrics = [AnswerMatchMetric()]
    if judge_model:
        metrics.append(semantic_correctness(judge_model))
    results = [await _run_task(task, agent) for task in tasks]
    if not results:
        raise ValueError("No GAIA tasks were supplied for evaluation.")
    cases = {
        index: to_test_case(result, index)
        for index, result in enumerate(results)
        if result.error is None
        and result.task.final_answer is not None
        and result.task.final_answer.strip()
    }
    if not cases:
        return results

    def grade():
        return deepeval_evaluate(
            test_cases=list(cases.values()),
            metrics=metrics,
            async_config=AsyncConfig(run_async=False),
            cache_config=CacheConfig(write_cache=False, use_cache=False),
            error_config=ErrorConfig(ignore_errors=True),
            display_config=DisplayConfig(
                show_indicator=False,
                print_results=False,
                inspect_after_run=False,
            ),
        )

    graded = await asyncio.to_thread(grade)
    by_name = {result.name: result for result in graded.test_results}
    for index, case in cases.items():
        data = by_name[case.name].metrics_data or []
        baseline = next(metric for metric in data if metric.name == "Answer Match")
        results[index] = replace(
            results[index],
            correct=baseline.success if baseline.error is None else None,
            error=baseline.error,
            metrics=[metric.model_dump(mode="json") for metric in data],
        )
    return results
