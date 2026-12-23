"""Persist evaluation results and the conversation traces available to the runner."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .evaluator import EvalResult
from .redundancy import annotate
from .scoring import scoring_metadata
from .view import render_viewer


def summarize_results(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Partition results into scores, runtime errors, grading errors, or unscored.

    Args:
        rows: Serialized result records, including historical records.

    Returns:
        Exclusive outcome counts; errors retains its runtime-error meaning.
    """
    summary: dict[str, int] = {
        "total": 0,
        "correct": 0,
        "wrong": 0,
        "errors": 0,
        "grading_errors": 0,
        "unscored": 0,
    }
    row: Mapping[str, Any]
    for row in rows:
        summary["total"] += 1
        if row.get("error") is not None:
            summary["errors"] += 1
        elif row.get("grading_error") is not None:
            summary["grading_errors"] += 1
        elif row.get("correct") is True:
            summary["correct"] += 1
        elif row.get("correct") is False:
            summary["wrong"] += 1
        else:
            summary["unscored"] += 1
    return summary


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
                "grading_error": result.grading_error,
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
    summary: dict[str, int] = summarize_results(rows)
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "metadata": {**dict(metadata or {}), "grading": scoring_metadata()},
        "summary": summary,
        "results": rows,
    }
    annotate(report, {"traces": traces})
    # Serialize before creating files, so invalid metadata leaves no partial run.
    report_json = json.dumps(report, ensure_ascii=False, indent=2)
    traces_json = json.dumps(
        {"schema_version": 1, "run_id": run_id, "traces": traces},
        ensure_ascii=False,
        indent=2,
    )
    viewer_html: str | None = (
        render_viewer(report, json.loads(traces_json))
        if report["metadata"].get("stage") != "agent_execution"
        else None
    )
    destination = Path(output_dir) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "results.json").write_text(report_json + "\n", encoding="utf-8")
    (destination / "traces.json").write_text(traces_json + "\n", encoding="utf-8")
    if viewer_html is not None:
        (destination / "trace.html").write_text(viewer_html, encoding="utf-8")
    return destination
