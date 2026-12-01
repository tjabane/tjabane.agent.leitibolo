"""Persist evaluation results and the conversation traces available to the runner."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .evaluator import EvalResult


def save_results(
    results: Iterable[EvalResult],
    output_dir: str | Path = ".runs/evals",
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save results.json and traces.json in a new run directory and return it.

    Metadata must be JSON serializable; callers should pass only nonsecret run
    settings. Traces contain recorded context events, not model-internal reasoning.
    Missing agent contexts are represented by null rather than an empty trace.
    """
    created_at = datetime.now(UTC)
    run_id = f"{created_at:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
    rows = []
    traces = []
    for result in results:
        run = result.agent_result
        rows.append(
            {
                "task": asdict(result.task),
                "answer": result.answer,
                "correct": result.correct,
                "duration_seconds": result.duration_seconds,
                "error": result.error,
                "metrics": result.metrics,
                "agent_result": asdict(run.result) if run else None,
                "context_run_id": run.context.run_id if run else None,
            }
        )
        traces.append(
            {
                "task_id": result.task.task_id,
                "context_run_id": run.context.run_id if run else None,
                "events": [
                    {**asdict(event), "timestamp": event.timestamp.isoformat()}
                    for event in run.context.events
                ]
                if run
                else None,
            }
        )
    summary = {
        "total": len(rows),
        "correct": sum(row["correct"] is True for row in rows),
        "wrong": sum(row["correct"] is False for row in rows),
        "errors": sum(row["error"] is not None for row in rows),
        "unscored": sum(
            row["correct"] is None and row["error"] is None for row in rows
        ),
    }
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "metadata": dict(metadata or {}),
        "summary": summary,
        "results": rows,
    }
    # Serialize before creating files, so invalid metadata leaves no partial run.
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    traces_json = json.dumps(
        {"schema_version": 1, "run_id": run_id, "traces": traces},
        ensure_ascii=False,
        indent=2,
    )
    destination = Path(output_dir) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "results.json").write_text(report_json + "\n", encoding="utf-8")
    (destination / "traces.json").write_text(traces_json + "\n", encoding="utf-8")
    return destination
