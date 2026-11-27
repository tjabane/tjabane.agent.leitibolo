"""Run one GAIA task through the agent and grade its answer."""

import json
from pathlib import Path
from time import monotonic

from agent_harness.agent.agent import Agent

from .schemas import EvalResult
from .scorer import score_answer


def evaluate_task(task: dict[str, str], agent: Agent | None = None) -> EvalResult:
    """Pass only the question to Agent; grade against the reference afterward."""
    started = monotonic()
    prediction = (agent or Agent()).run(task["Question"])
    duration = monotonic() - started
    reference = task["Final answer"]
    return EvalResult(
        task_id=task["task_id"],
        prediction=prediction,
        reference_answer=reference,
        correct=score_answer(prediction, reference),
        duration_seconds=duration,
    )


def write_result(result: EvalResult, output_file: str | Path) -> Path:
    """Append one result to a JSONL file."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "task_id": result.task_id,
        "prediction": result.prediction,
        "correct": result.correct,
        "duration_seconds": result.duration_seconds,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
