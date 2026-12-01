"""Run GAIA evaluations with ``python -m evals`` from the repository root."""

import argparse
import asyncio
from dataclasses import replace

from evals.config import ModelSettings

from .agent_factory import create_agent
from .evaluator import evaluate
from .gaia import load_tasks
from .report import save_results


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


async def run(args: argparse.Namespace) -> int:
    settings = ModelSettings.from_env(default_model=args.model)
    model = args.model or settings.model
    print(
        f"Loading GAIA level {args.level}: first {args.top_n} validation tasks...",
        flush=True,
    )
    tasks = load_tasks(
        level=args.level,
        top_n=args.top_n,
        include_attachments=not args.exclude_attachments,
    )
    if not tasks:
        raise ValueError("No GAIA tasks were loaded.")

    print(f"Evaluating {len(tasks)} tasks with {model}...", flush=True)
    async with create_agent(
        replace(settings, model=model),
        tool_names=args.tools,
        max_iterations=args.max_iterations,
        max_tokens=args.max_tokens,
    ) as agent:
        results = await evaluate(tasks, agent, judge_model=args.judge_model)

    destination = save_results(
        results,
        args.output_dir,
        metadata={
            "model": model,
            "dataset": "gaia-benchmark/GAIA",
            "split": "validation",
            "level": args.level,
            "top_n": args.top_n,
            "exclude_attachments": args.exclude_attachments,
            "tools": args.tools,
            "max_iterations": args.max_iterations,
            "max_tokens": args.max_tokens,
            "instructions": agent.instructions,
            "evaluation_framework": "deepeval",
            "judge_model": args.judge_model,
        },
    )
    print(f"Saved results and traces to {destination}", flush=True)

    for result in results:
        status = (
            "ERROR"
            if result.error is not None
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
        for metric in result.metrics:
            if metric["name"] != "Answer Match":
                print(f"{metric['name']}: {metric['score']} — {metric['reason']}")
                if metric.get("error"):
                    print(f"Grading error: {metric['error']}")

    correct = sum(result.correct is True for result in results)
    wrong = sum(result.correct is False for result in results)
    errors = sum(result.error is not None for result in results)
    unscored = len(results) - correct - wrong - errors
    print(
        f"\nCorrect: {correct}/{len(results)}; wrong: {wrong}; "
        f"errors: {errors}; unscored: {unscored}"
    )
    return 0 if correct == len(results) else 1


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
        "--tools",
        nargs="*",
        choices=("math", "web_search"),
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
