"""Regrade immutable saved outputs locally with the current deterministic policy."""

import argparse
import copy
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.test_case import LLMTestCase

from .metrics import AnswerMatchMetric
from .report import summarize_results
from .scoring import extract_final_answer, scoring_metadata


def regrade_report(
    source: str | Path, output_dir: str | Path = ".runs/regrades"
) -> Path:
    """Regrade successful raw responses and write a new report with source lineage.

    Runtime errors remain errors, and their unreturned candidates are never scored.
    Old scores are retained under source_grading. No agents or model judges run.

    Args:
        source: Original results.json file or its containing run directory.
        output_dir: Parent directory for a new regrade run.

    Returns:
        New directory containing results.json and preserved traces.json.

    Raises:
        ValueError: If the original report is invalid or the output would modify it.
        OSError: If source reading or output persistence fails.
    """
    source_path: Path = Path(source).resolve()
    if source_path.is_dir():
        source_path = source_path / "results.json"
    raw_source: bytes = source_path.read_bytes()
    report: dict[str, Any] = json.loads(raw_source)
    if not isinstance(report, dict) or not isinstance(report.get("results"), list):
        raise ValueError("Source report must contain a results list.")
    rows: list[dict[str, Any]] = copy.deepcopy(report["results"])
    row: dict[str, Any]
    for row in rows:
        row["source_grading"] = {
            key: copy.deepcopy(row.get(key))
            for key in ("answer", "correct", "error", "grading_error", "metrics")
        }
        row["correct"] = None
        row["grading_error"] = None
        row["metrics"] = []
        # Prior runtime errors remain failures even if traces contain a correct guess.
        if row.get("error") is not None:
            continue
        reference: str | None = row["task"].get("final_answer")
        if reference is None or not reference.strip():
            continue
        raw_result: Any = row.get("agent_result")
        if not isinstance(raw_result, dict) or not isinstance(
            raw_result.get("value"), str
        ):
            row["grading_error"] = "Missing successful raw response; cannot re-extract."
            continue
        response: str = raw_result["value"]
        row["answer"] = extract_final_answer(response)
        metric: AnswerMatchMetric = AnswerMatchMetric()
        metric.measure(
            LLMTestCase(
                input=row["task"]["question"],
                actual_output=response,
                expected_output=reference,
            )
        )
        row["correct"] = metric.success
        row["metrics"] = [
            {
                "name": "Answer Match",
                "score": metric.score,
                "threshold": 1.0,
                "success": metric.success,
                "reason": metric.reason,
                "error": None,
            }
        ]
    created_at: datetime = datetime.now(UTC)
    run_id: str = f"{created_at:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
    destination: Path = Path(output_dir).resolve() / run_id
    if destination == source_path.parent:
        raise ValueError("A regrade cannot overwrite its source run.")
    trace_path: Path = source_path.with_name("traces.json")
    traces: dict[str, Any] = (
        json.loads(trace_path.read_text(encoding="utf-8"))
        if trace_path.exists()
        else {"schema_version": 1, "traces": [], "source_trace_missing": True}
    )
    traces["run_id"] = run_id
    regraded: dict[str, Any] = {
        **report,
        "schema_version": 1,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "metadata": {
            **report.get("metadata", {}),
            "grading": scoring_metadata(),
            "stage": "regrade",
            "judge_model": None,
            "regrade": {
                "source_report": str(source_path),
                "source_sha256": hashlib.sha256(raw_source).hexdigest(),
                "source_run_id": report.get("run_id"),
                "source_grading": report.get("metadata", {}).get("grading"),
                "source_judge_model": report.get("metadata", {}).get("judge_model"),
                "source_summary": report.get("summary"),
                "model_calls": 0,
                "semantic_scores_reused": False,
            },
        },
        "summary": summarize_results(rows),
        "results": rows,
    }
    report_json: str = json.dumps(regraded, ensure_ascii=False, indent=2) + "\n"
    traces_json: str = json.dumps(traces, ensure_ascii=False, indent=2) + "\n"
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "results.json").write_text(report_json, encoding="utf-8")
    (destination / "traces.json").write_text(traces_json, encoding="utf-8")
    return destination


def main() -> None:
    """Run offline regrading for one or more saved result files."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="+", help="Saved results.json files or run dirs."
    )
    parser.add_argument("--output-dir", default=".runs/regrades")
    args: argparse.Namespace = parser.parse_args()
    source: str
    try:
        for source in args.sources:
            destination: Path = regrade_report(source, args.output_dir)
            report: dict[str, Any] = json.loads(
                (destination / "results.json").read_text(encoding="utf-8")
            )
            print(f"{source}: {report['summary']}; saved to {destination}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Regrade failed: {error}\n")


if __name__ == "__main__":
    main()
