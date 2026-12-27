"""Measure repeated tool work from saved events without executing their contents."""

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def _signature(message: Record) -> tuple[str, str]:
    """Identify matching arguments while ignoring harmless syntax differences.

    Args:
        message: Serialized tool call.

    Returns:
        Tool name and canonical arguments.
    """
    name: str = message["name"]
    args: Record = dict(message["arguments"])
    field: str = "expression" if name == "math" else "code"
    source: Any = args.get(field)
    if name in ("math", "run_python") and isinstance(source, str):
        try:
            args[field] = ast.dump(
                ast.parse(source.strip() if name == "math" else source)
            )
        except (SyntaxError, ValueError, RecursionError):
            pass
    return name, json.dumps(args, sort_keys=True)


def _successful(name: str, output: str) -> bool:
    """Exclude common in-band execution errors from the repeat count.

    Args:
        name: Tool name.
        output: Recorded observation.

    Returns:
        Whether the output is eligible for comparison.
    """
    if name == "run_shell":
        return output.split("\n", 1)[0] == "Exit code: 0"
    if name == "run_python":
        return not re.search(r"(?m)^\w*(?:Error|Exception|Interrupt|Exit):", output)
    return True


def measure(events: list[Record] | None) -> Record | None:
    """Flag later successful calls matching an earlier input and observation.

    Args:
        events: Ordered events for one question, or None for a missing trace.

    Returns:
        Counts, rate and one-based event references, or None without a trace.
    """
    if events is None:
        return None
    pending: dict[str, tuple[int, tuple[str, str]]] = {}
    first: dict[tuple[str, str, str], int] = {}
    flags: list[Record] = []
    total: int = 0
    index: int
    event: Record
    for index, event in enumerate(events, 1):
        message: Record = event["message"]
        if message["type"] == "tool_call":
            total += 1
            pending[message["call_id"]] = (index, _signature(message))
        elif message["type"] == "tool_result":
            call: tuple[int, tuple[str, str]] | None = pending.pop(
                message["call_id"], None
            )
            output: Any = message["outcome"].get("value")
            if call is None or not isinstance(output, str):
                continue
            position: int
            signature: tuple[str, str]
            position, signature = call
            if not _successful(signature[0], output):
                continue
            key: tuple[str, str, str] = (*signature, output)
            if key in first:
                flags.append(
                    {"tool": signature[0], "event": position, "repeats": first[key]}
                )
            else:
                first[key] = position
    return {
        "total": total,
        "redundant": len(flags),
        "rate": len(flags) / total if total else None,
        "flags": flags,
    }


def annotate(report: Record, traces: Record) -> None:
    """Add task metrics and a call-weighted run summary in place.

    Args:
        report: Report with one result per trace.
        traces: Matching serialized conversation histories.
    """
    total: int = 0
    redundant: int = 0
    measured: int = 0
    row: Record
    trace: Record
    for row, trace in zip(report["results"], traces["traces"], strict=True):
        stats: Record | None = measure(trace["events"])
        row["tool_redundancy"] = stats
        if stats is not None:
            measured += 1
            total += stats["total"]
            redundant += stats["redundant"]
    report["tool_redundancy"] = {
        "measured_tasks": measured,
        "total": total,
        "redundant": redundant,
        "rate": redundant / total if total else None,
    }


def main() -> None:
    """Print offline metrics for a GAIA or playground run directory."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory: Path = parser.parse_args().directory
    path: Path = directory / "traces.json"
    traces: Record = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else json.loads((directory / "trace.json").read_text(encoding="utf-8"))[
            "traces"
        ]
    )
    report: Record = {
        "results": [{"task_id": item["task_id"]} for item in traces["traces"]]
    }
    annotate(report, traces)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
