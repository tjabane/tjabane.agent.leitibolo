"""Generate a standalone, offline HTML viewer for saved evaluation traces."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def render_viewer(report: Mapping[str, Any], traces: Mapping[str, Any]) -> str:
    """Embed a matching report and its traces in a self-contained viewer.

    Args:
        report: Serialized evaluation results.
        traces: Serialized conversation events from the same run, in input order.

    Returns:
        HTML that works offline without a server or external assets.

    Raises:
        ValueError: If the report and trace records do not match.
        OSError: If a viewer asset cannot be read.
    """
    rows: Any = report.get("results")
    entries: Any = traces.get("traces")
    if report.get("run_id") != traces.get("run_id"):
        raise ValueError("Results and traces must belong to the same run.")
    if not isinstance(rows, list) or not isinstance(entries, list):
        raise ValueError("Expected results and traces lists.")
    if len(rows) != len(entries):
        raise ValueError("Results and traces must have the same number of tasks.")
    row: dict[str, Any]
    entry: dict[str, Any]
    for row, entry in zip(rows, entries, strict=True):
        if row.get("task", {}).get("task_id") != entry.get("task_id"):
            raise ValueError("Results and traces must have matching task order.")
        if row.get("context_run_id") != entry.get("context_run_id"):
            raise ValueError("Results and traces must have matching context IDs.")
    data: str = json.dumps({"report": report, "traces": traces}, ensure_ascii=False)
    # Script data is untrusted: a source excerpt may contain an HTML closing tag.
    data = (
        data.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    assets: Path = Path(__file__).parent
    template: str = (assets / "trace_viewer.html").read_text(encoding="utf-8")
    script: str = (assets / "trace_viewer.js").read_text(encoding="utf-8")
    return template.replace("/* VIEWER_SCRIPT */", script).replace(
        "/* TRACE_DATA */", data
    )


def main() -> None:
    """Generate trace.html in a saved run directory using existing JSON files.

    Raises:
        SystemExit: If input files are missing or invalid.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Build an offline HTML viewer for a saved evaluation run."
    )
    parser.add_argument(
        "run_dir", type=Path, help="Directory with results and traces JSON."
    )
    args: argparse.Namespace = parser.parse_args()
    directory: Path = args.run_dir
    try:
        report: dict[str, Any] = json.loads(
            (directory / "results.json").read_text(encoding="utf-8")
        )
        traces: dict[str, Any] = json.loads(
            (directory / "traces.json").read_text(encoding="utf-8")
        )
        destination: Path = directory / "trace.html"
        destination.write_text(render_viewer(report, traces), encoding="utf-8")
    except (OSError, ValueError, AttributeError, TypeError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"Trace viewer: {destination.resolve()}")


if __name__ == "__main__":
    main()
