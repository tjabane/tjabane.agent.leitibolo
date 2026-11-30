"""Run GAIA tasks through an agent and score the answers."""

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

from agent_harness.agent.agent import Agent, AgentResult
from agent_harness.library.result import Err

from .gaia import GaiaTask


@dataclass(frozen=True)
class EvalResult:
    task: GaiaTask
    agent_result: AgentResult | None
    correct: bool | None
    duration_seconds: float
    error: str | None = None


def score_answer(prediction: str, reference: str) -> bool:
    """Compare answers exactly after trimming surrounding whitespace.

    This is a basic development scorer, not the official GAIA scoring rules.
    """
    return prediction.strip() == reference.strip()


async def evaluate_task(task: GaiaTask, agent: Agent) -> EvalResult:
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

    reference = task.final_answer
    correct = (
        score_answer(run.result.value, reference)
        if reference is not None and reference.strip()
        else None
    )
    return EvalResult(task, run, correct, duration)


async def evaluate(tasks: Iterable[GaiaTask], agent: Agent) -> list[EvalResult]:
    """Evaluate sequentially; Agent.run creates a fresh context for each task."""
    results = [await evaluate_task(task, agent) for task in tasks]
    if not results:
        raise ValueError("No GAIA tasks were supplied for evaluation.")
    return results
