"""Evaluate trace reviews against GAIA outcomes without changing the scorer."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BASE: Path = Path(__file__).with_name("capabilities")
DIMENSIONS: tuple[str, ...] = (
    "planning",
    "progress",
    "tool_use",
    "grounding",
    "recovery",
    "verification",
    "instructions",
)
FIELDS: tuple[str, ...] = ("inputs", "skills", "structure", "checks")
Review = dict[str, str]
Record = dict[str, Any]


def indexed(rows: list[Record]) -> dict[str, Record]:
    index: dict[str, Record] = {row["task_id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate task ID")
    return index


def read_csv(path: Path) -> dict[str, Review]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return indexed(list(csv.DictReader(stream)))


def classify(review: Review, events: int) -> tuple[str, dict[str, str]]:
    """Apply strict review rules to one attempt.

    Args:
        review: Dimension cells containing status, event numbers and reason.
        events: Number of saved events in this task trace.

    Returns:
        Overall behaviour and the individual dimension statuses.

    Raises:
        ValueError: A finding has invalid status, evidence or rationale.
    """
    states: dict[str, str] = {}
    dim: str
    cell: str
    status: str
    refs: str
    reason: str
    for dim in DIMENSIONS:
        cell = review.get(dim) or "unknown::No review"
        status, refs, reason = cell.split(":", 2)
        if status not in {"pass", "fail", "unknown", "na"} or not reason.strip():
            raise ValueError(f"Invalid finding for {dim}: {cell}")
        if (status in {"pass", "fail"} and not refs.split()) or any(
            not 1 <= int(n) <= events for n in refs.split()
        ):
            raise ValueError(f"Invalid evidence for {dim}: {cell}")
        states[dim] = status
    values: set[str] = set(states.values())
    if "fail" in values:
        return "fail", states
    if "unknown" in values or "pass" not in values:
        return "unresolved", states
    return "pass", states


def outcome(row: Record) -> str:
    if row.get("error") is not None:
        return "error"
    if row.get("grading_error") is not None:
        return "grading_error"
    if row.get("correct") is None:
        return "unscored"
    return "correct" if row["correct"] else "wrong"


def report(directory: Path, reviews: dict[str, Review]) -> str:
    """Join evaluator-only annotations and findings to a saved run.

    Args:
        directory: Run folder with results and optional traces.
        reviews: Findings keyed by task ID for this run.

    Returns:
        Markdown report with per-attempt and overlapping cohort counts.

    Raises:
        ValueError: Run identities, task IDs or evidence are inconsistent.
    """
    data: Record = json.loads((directory / "results.json").read_text(encoding="utf8"))
    run: str = data["run_id"]
    path: Path = directory / "traces.json"
    traces: Record = (
        json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    )
    if traces.get("run_id", run) != run:
        raise ValueError("Wrong trace run")
    history: dict[str, Record] = indexed(traces.get("traces", []))
    tags: dict[str, Review] = read_csv(BASE / "level_1.csv")
    register: dict[str, Review] = read_csv(BASE / "contamination_v1.csv")
    groups: defaultdict[str, Counter[str]] = defaultdict(Counter)
    dimensions: defaultdict[str, Counter[str]] = defaultdict(Counter)
    lines: list[str] = [
        f"# Behaviour review for {run}",
        "",
        "| Q | Outcome | Behaviour | Failed | Unknown |",
        "| --- | --- | --- | --- | --- |",
    ]
    seen: set[str] = set()
    row: Record
    key: str
    tag: Review
    review: Review
    trace: Record
    verdict: str
    states: dict[str, str]
    score: str
    dim: str
    state: str
    group: str
    counts: Counter[str]
    cohorts: list[str]
    for row in data["results"]:
        key = row["task"]["task_id"]
        if key in seen or key not in tags:
            raise ValueError(f"Duplicate or untagged task {key}")
        seen.add(key)
        tag = tags[key]
        review = reviews.get(key, {})
        trace = history.get(key, {})
        if review and review.get("run_id") != run:
            raise ValueError(f"Wrong review run for {key}")
        if trace and trace.get("context_run_id") != row.get("context_run_id"):
            raise ValueError(f"Wrong trace context for {key}")
        verdict, states = classify(review, len(trace.get("events") or []))
        score = outcome(row)
        for dim, state in states.items():
            dimensions[dim][state] += 1
        lines.append(
            f"| {tag['number']} | {score} | {verdict} | "
            + ", ".join(k for k, v in states.items() if v == "fail")
            + " | "
            + ", ".join(k for k, v in states.items() if v == "unknown")
            + " |"
        )
        cohorts = ["all"] + [
            f"{field}/{label}" for field in FIELDS for label in tag[field].split()
        ]
        if key in register:
            cohorts.append("contamination_v1/" + register[key]["cohort"])
        for group in set(cohorts):
            counts = groups[group]
            counts["total"] += 1
            counts[score] += 1
            counts[verdict] += 1
            if score == "correct":
                counts["correct_" + verdict] += 1
    if reviews.keys() - seen or history.keys() - seen:
        raise ValueError("Unexpected task outside this run")
    lines.extend(
        [
            "",
            "## Behaviour by dimension",
            "",
            "| Dimension | Pass | Fail | Unknown | N/A |",
            "|---|---|---|---|---|",
        ]
    )
    for dim, counts in dimensions.items():
        lines.append(
            f"| {dim} | {counts['pass']} | {counts['fail']} | "
            f"{counts['unknown']} | {counts['na']} |"
        )
    lines.extend(
        [
            "",
            "## Cohorts",
            "",
            "Percentages use all attempts in each row. Cohorts overlap.",
            "",
            "| Cohort | N | Correct | Accuracy | Accepted | Rate | Correct but failed "
            "| Correct unresolved | Failed | Unresolved | Wrong | Error | Grading err "
            "| Unscored |",
            "|" + "---|" * 14,
        ]
    )
    n: int
    for group, counts in sorted(groups.items()):
        n = counts["total"]
        lines.append(
            f"| {group} | {n} | {counts['correct']} | "
            f"{counts['correct'] / n:.1%} | {counts['correct_pass']} | "
            f"{counts['correct_pass'] / n:.1%} | {counts['correct_fail']} | "
            f"{counts['correct_unresolved']} | {counts['fail']} | "
            f"{counts['unresolved']} | {counts['wrong']} | {counts['error']} | "
            f"{counts['grading_error']} | {counts['unscored']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    mode.add_argument("--reviews", type=Path)
    mode.add_argument("--template", type=Path, help="Create a blank review CSV")
    args: argparse.Namespace = parser.parse_args()
    if args.template:
        data: Record = json.loads(
            (args.directory / "results.json").read_text(encoding="utf8")
        )
        with args.template.open("x", newline="", encoding="utf8") as stream:
            writer: Any = csv.writer(stream)
            writer.writerow(["run_id", "task_id", *DIMENSIONS, "integrity"])
            row: Record
            for row in data["results"]:
                writer.writerow(
                    [
                        data["run_id"],
                        row["task"]["task_id"],
                        *([""] * (len(DIMENSIONS) + 1)),
                    ]
                )
        return
    print(report(args.directory, read_csv(args.reviews) if args.reviews else {}))


if __name__ == "__main__":
    main()
