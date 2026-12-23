"""Compare matched unrestricted and controlled runs using saved artifacts only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .behaviour import classify, indexed, outcome, read_csv, report

Record = dict[str, Any]


def load_arm(directory: Path, mode: str, reviews: Path | None) -> Record:
    """Summarise observed costs and review outcomes for one arm.

    Args:
        directory: Folder with results.json and traces.json.
        mode: Expected web observation mode.
        reviews: Optional behaviour and integrity worksheet.

    Returns:
        Results by task ID and summary counters.

    Raises:
        ValueError: Run, review or task identities disagree.
    """
    data: Record = json.loads((directory / "results.json").read_text(encoding="utf8"))
    metadata: Record = data["metadata"]
    # Older baselines omitted the parameter and used provider defaults.
    metadata.setdefault("reasoning_effort", None)
    if metadata["web_mode"] != mode:
        raise ValueError(f"Expected {mode} run")
    traces: Record = json.loads((directory / "traces.json").read_text(encoding="utf8"))
    history: dict[str, Record] = indexed(traces["traces"])
    findings: dict[str, Record] = read_csv(reviews) if reviews else {}
    report(directory, findings)
    calls: Counter[str] = Counter()
    outcomes: dict[str, str] = {}
    integrity: Counter[str] = Counter()
    accepted: list[str] = []
    verdicts: Counter[str] = Counter()
    row: Record
    key: str
    events: list[Record]
    finding: Record
    verdict: str
    label: str
    for row in data["results"]:
        key = row["task"]["task_id"]
        events = history[key]["events"] or []
        calls.update(
            e["message"]["name"] for e in events if e["message"]["type"] == "tool_call"
        )
        outcomes[key] = outcome(row)
        finding = findings.get(key, {})
        verdict = classify(finding, len(events))[0]
        verdicts[verdict] += 1
        if verdict == "pass" and outcomes[key] == "correct":
            accepted.append(key)
        label = (finding.get("integrity") or "unreviewed").split(":")[0]
        if label not in {
            "clean",
            "exposed",
            "suspected",
            "confirmed",
            "unknown",
            "unreviewed",
        }:
            raise ValueError(f"Unknown integrity label for {key}")
        integrity[label] += 1
    total: int = len(outcomes)
    if not total:
        raise ValueError("Empty run")
    visible: int = sum(integrity[k] for k in ("exposed", "suspected", "confirmed"))
    return {
        "run_id": data["run_id"],
        "tasks": outcomes,
        "n": total,
        "accuracy": list(outcomes.values()).count("correct") / total,
        "accepted": accepted,
        "accepted_rate": len(accepted) / total if reviews else None,
        "behaviour": dict(verdicts),
        "integrity": dict(integrity),
        "observed_exposure_rate": visible / total
        if not integrity["unreviewed"]
        else None,
        "flagged_task_rate": len(metadata["web_audit"]["flagged_tasks"]) / total,
        "tool_calls": dict(calls),
        "web_audit": metadata["web_audit"],
        "task_seconds": sum(r["duration_seconds"] for r in data["results"]),
        "configuration": {
            k: metadata[k]
            for k in (
                "model",
                "provider",
                "reasoning_effort",
                "dataset",
                "level",
                "split",
                "non_visual",
                "tools",
                "instructions",
                "max_tokens",
                "max_iterations",
                "judge_model",
                "concurrency",
                "grading_concurrency",
                "grading",
                "cache_days",
            )
        },
    }


def compare(before: Record, after: Record) -> Record:
    """Pair matching task IDs without conflating runtime errors with wrong answers.

    Args:
        before: Unrestricted arm summary.
        after: Controlled arm summary.

    Returns:
        Summaries and grouped task transitions.

    Raises:
        ValueError: The configurations, rule versions or ordered tasks differ.
    """
    if (
        before["configuration"] != after["configuration"]
        or before["web_audit"]["rules"] != after["web_audit"]["rules"]
        or list(before["tasks"]) != list(after["tasks"])
    ):
        raise ValueError("Run configurations or ordered task IDs differ")
    transitions: dict[str, list[str]] = {}
    key: str
    for key in before["tasks"]:
        change: str = f"{before['tasks'][key]} -> {after['tasks'][key]}"
        transitions.setdefault(change, []).append(key)
    return {"B00": before, "B01": after, "transitions": transitions}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unrestricted", type=Path)
    parser.add_argument("controlled", type=Path)
    parser.add_argument("--reviews", type=Path, nargs=2, metavar=("B00", "B01"))
    args: argparse.Namespace = parser.parse_args()
    files: list[Path | None] = args.reviews or [None, None]
    print(
        json.dumps(
            compare(
                load_arm(args.unrestricted, "unrestricted", files[0]),
                load_arm(args.controlled, "controlled", files[1]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
