"""Run the single-question GAIA smoke evaluation."""

import argparse
import json
from pathlib import Path

from .dataset import load_task
from .report import summarize
from .runner import evaluate_task, write_result

DEFAULT_TASK_ID = "e1fc63a2-da7a-432f-be78-7c4a95598703"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one GAIA validation question")
    parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
    parser.add_argument("--output", default=".runs/gaia/smoke")
    args = parser.parse_args()

    task = load_task(args.task_id)
    result = evaluate_task(task)
    output_dir = Path(args.output)
    write_result(result, output_dir / "results.jsonl")
    summary = summarize([result])
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                **summary,
                "task_id": result.task_id,
                "prediction": result.prediction,
                "actual_answer": result.reference_answer,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
