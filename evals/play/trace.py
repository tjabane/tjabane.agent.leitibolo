"""Save playground traces and Python or Bash snippets."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent_harness.agent.agent import AgentResult
from agent_harness.agent.context import Event
from agent_harness.agent.messages import Message, ToolCall
from agent_harness.library.result import Err, Ok
from evals.redundancy import annotate
from evals.view import render_viewer


def save_trace(
    response: AgentResult,
    query: str,
    instructions: str,
    model: str,
    duration: float,
    root: Path = Path(".runs/play"),
    *,
    tools: tuple[str, ...] = ("run_python", "run_shell"),
) -> Path:
    """Write the viewer, its input data and each Python or Bash snippet.

    Args:
        response: Completed agent run, including failures.
        query: Original question.
        instructions: System prompt with agent policy applied.
        model: Model identifier.
        duration: Elapsed seconds.
        root: Parent directory for run folders.
        tools: Tool names offered to the model.

    Returns:
        Absolute path to the offline viewer.

    Raises:
        OSError: If the run directory or its files cannot be written.
    """
    run_id: str = response.context.run_id
    directory: Path = root / run_id
    code_dir: Path = directory / "code"
    code_dir.mkdir(parents=True)
    events: list[dict[str, Any]] = []
    step: int = 0
    event: Event
    for event in response.context.events:
        record: dict[str, Any] = asdict(event)
        record["timestamp"] = event.timestamp.isoformat()
        message: Message = event.message
        if isinstance(message, ToolCall) and message.name in (
            "run_python",
            "run_shell",
        ):
            shell: bool = message.name == "run_shell"
            extension: str = "sh" if shell else "py"
            code: Any = message.arguments.get("command" if shell else "code")
            if isinstance(code, str):
                step += 1
                path: Path = code_dir / f"step_{step:02d}.{extension}"
                path.write_text(code, encoding="utf-8", newline="")
                record["code_file"] = path.relative_to(directory).as_posix()
        events.append(record)

    row: dict[str, Any] = {
        "task": {"task_id": "play", "question": query},
        "context_run_id": run_id,
        "duration_seconds": duration,
        "answer": response.result.value if isinstance(response.result, Ok) else None,
        "error": response.result.error if isinstance(response.result, Err) else None,
    }
    report: dict[str, Any] = {
        "run_id": run_id,
        "created_at": events[0]["timestamp"] if events else None,
        "metadata": {
            "model": model,
            "tools": list(tools),
            "system_prompt": instructions,
        },
        "results": [row],
    }
    traces: dict[str, Any] = {
        "run_id": run_id,
        "traces": [{"task_id": "play", "context_run_id": run_id, "events": events}],
    }
    annotate(report, traces)
    (directory / "trace.json").write_text(
        json.dumps({"report": report, "traces": traces}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    viewer: Path = directory / "trace.html"
    viewer.write_text(render_viewer(report, traces), encoding="utf-8")
    return viewer.resolve()
