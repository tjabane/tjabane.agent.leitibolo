"""Run GAIA evaluations with ``python -m evals`` from the repository root."""

import argparse
import asyncio
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_harness.agent.agent import Agent
from agent_harness.agent.policy import AgentPolicy
from evals.config import ModelSettings

from .agent_factory import create_agent
from .evaluator import EvalResult, evaluate
from .gaia import GaiaTask, load_tasks
from .prompts import GAIA_PROMPT
from .report import save_results, summarize_results


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


async def run(args: argparse.Namespace) -> int:
    settings: ModelSettings = ModelSettings.from_env(default_model=args.model)
    model: str = args.model or settings.model
    print(
        f"Loading GAIA level {args.level}: first {args.top_n} validation tasks...",
        flush=True,
    )
    tasks: list[GaiaTask] = load_tasks(
        level=args.level,
        top_n=args.top_n,
        include_attachments=not args.exclude_attachments,
    )
    if not tasks:
        raise ValueError("No GAIA tasks were loaded.")

    checkpoint_root: Path = Path(args.output_dir) / f"checkpoints-{uuid4().hex}"
    checkpoint_root.mkdir(parents=True, exist_ok=False)
    metadata: dict[str, Any] = {
        "model": model,
        "provider": settings.provider,
        "dataset": "gaia-benchmark/GAIA",
        "split": "validation",
        "level": args.level,
        "top_n": args.top_n,
        "exclude_attachments": args.exclude_attachments,
        "tools": args.tools,
        "max_iterations": args.max_iterations,
        "max_tokens": args.max_tokens,
        "instructions": AgentPolicy().amend_instructions(
            GAIA_PROMPT, args.max_iterations
        ),
        "evaluation_framework": "deepeval",
        "judge_model": args.judge_model,
        "concurrency": args.concurrency,
        "grading_concurrency": args.grading_concurrency,
        "checkpoint_dir": str(checkpoint_root),
    }

    def worker_agent() -> AbstractAsyncContextManager[Agent]:
        """Create an independent agent and managed model client for one worker.

        Returns:
            Context manager that closes the worker client on exit.
        """
        return create_agent(
            replace(settings, model=model),
            tool_names=args.tools,
            max_iterations=args.max_iterations,
            max_tokens=args.max_tokens,
        )

    def checkpoint(index: int, result: EvalResult) -> None:
        """Persist a completed execution before grading begins.

        Args:
            index: Zero-based input index, distinguishing repeated task IDs.
            result: Execution result with its available conversation trace.
        """
        save_results(
            [result],
            checkpoint_root,
            metadata={**metadata, "stage": "agent_execution", "task_index": index},
        )
        print(
            f"Completed task {index + 1}/{len(tasks)}: {result.task.task_id} "
            f"({result.duration_seconds:.2f}s); "
            + (f"error: {result.error}" if result.error else "grading pending"),
            flush=True,
        )

    print(
        f"Evaluating {len(tasks)} tasks with {model}; "
        f"concurrency={args.concurrency}...",
        flush=True,
    )
    print(f"Execution checkpoints: {checkpoint_root}", flush=True)
    results: list[EvalResult] = await evaluate(
        tasks,
        agent_factory=worker_agent,
        judge_model=args.judge_model,
        concurrency=args.concurrency,
        grading_concurrency=args.grading_concurrency,
        on_task_complete=checkpoint,
    )
    destination: Path = save_results(results, args.output_dir, metadata=metadata)
    print(f"Saved results and traces to {destination}", flush=True)
    print(f"Trace viewer: {destination / 'trace.html'}", flush=True)

    for result in results:
        status = (
            "ERROR"
            if result.error is not None
            else "GRADING ERROR"
            if result.grading_error is not None
            else "UNSCORED"
            if result.correct is None
            else "PASS"
            if result.correct
            else "FAIL"
        )
        print(f"\n{status}: {result.task.task_id} ({result.duration_seconds:.2f}s)")
        print(f"Question: {result.task.question}")
        if result.answer is not None:
            print(f"Answer: {result.answer!r}")
        print(f"Reference: {result.task.final_answer!r}")
        if result.error is not None:
            print(f"Error: {result.error}")
        if result.grading_error is not None:
            print(f"Grading error: {result.grading_error}")
        for metric in result.metrics:
            if metric["name"] != "Answer Match":
                print(f"{metric['name']}: {metric['score']} — {metric['reason']}")
                if metric.get("error"):
                    print(f"Grading error: {metric['error']}")

    counts: dict[str, int] = summarize_results(
        [
            {
                "correct": result.correct,
                "error": result.error,
                "grading_error": result.grading_error,
            }
            for result in results
        ]
    )
    print(
        f"\nCorrect: {counts['correct']}/{len(results)}; wrong: {counts['wrong']}; "
        f"runtime errors: {counts['errors']}; "
        f"grading errors: {counts['grading_errors']}; "
        f"unscored: {counts['unscored']}"
    )
    return 0 if counts["correct"] == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GAIA validation evaluations.")
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--top-n", type=positive_int, default=5)
    parser.add_argument(
        "--exclude-attachments",
        action="store_true",
        help="Exclude tasks with files before selecting the first N questions.",
    )
    parser.add_argument("--model", help="Override MODEL_NAME.")
    parser.add_argument(
        "--judge-model",
        help="Add DeepEval G-Eval semantic grading using this judge model.",
    )
    parser.add_argument(
        "--output-dir", default=".runs/evals", help="Parent directory for saved runs."
    )
    parser.add_argument("--max-iterations", type=positive_int, default=10)
    parser.add_argument("--max-tokens", type=positive_int, default=2048)
    parser.add_argument(
        "--concurrency",
        type=positive_int,
        default=1,
        help="Maximum concurrent agent tasks (default: 1).",
    )
    parser.add_argument(
        "--grading-concurrency",
        type=positive_int,
        default=1,
        help="DeepEval concurrency with an optional semantic judge (default: 1).",
    )
    parser.add_argument(
        "--tools",
        nargs="*",
        choices=("math", "web_search", "exa_search", "web_browse", "file_reader"),
        default=["math", "web_search"],
    )
    args = parser.parse_args()
    try:
        code = asyncio.run(run(args))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted.\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
