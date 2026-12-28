"""Run GAIA evaluations with ``python -m evals`` from the repository root."""

import argparse
import asyncio
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_harness.agent import (
    DEFAULT_ORCHESTRATOR_INSTRUCTIONS,
    Agent,
    compose_react_instructions,
)
from agent_harness.llm import ReasoningEffort
from agent_harness.llm.usage import TokenUsage
from agent_harness.tools import (
    GeminiMediaProvider,
    MediaProvider,
    OpenAIMediaProvider,
)
from evals.config import ModelSettings

from .agent_factory import create_agent
from .evaluator import EvalResult, evaluate
from .gaia import GaiaTask, load_tasks
from .prompts import CODE_TODO_PREFIX, GAIA_PROMPT
from .report import save_results, summarize_results


def positive_int(value: str) -> int:
    """Parse a positive integer CLI argument.

    Args:
        value: Raw string from ``argparse``.

    Returns:
        Parsed positive integer.

    Raises:
        argparse.ArgumentTypeError: If ``value`` is not a positive integer.
    """
    number: int = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


async def run(args: argparse.Namespace) -> int:
    """Execute the configured GAIA evaluation and save JSON reports.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 when every task passes, 1 otherwise).

    Raises:
        ValueError: If no GAIA tasks are loaded.
    """
    delegate: bool = getattr(args, "delegate", False)
    worker_max_iterations: int = getattr(args, "worker_max_iterations", 8)
    sandbox_backend: str = getattr(args, "sandbox", "local")
    media_provider_name: str = getattr(args, "media_provider", "gemini") or "gemini"
    media_model: str | None = getattr(args, "media_model", None)
    with_media: bool = getattr(args, "with_media", False) or bool(media_model)
    with_todo: bool = getattr(args, "with_todo", False)

    tools: list[str]
    if delegate:
        tools = ["todo", "think", "delegate_code"]
        if with_media:
            tools.append("media_reader")
        instructions: str = GAIA_PROMPT
    else:
        tools = list(args.tools)
        if with_media and "media_reader" not in tools:
            tools.append("media_reader")
        if with_todo:
            for name in ("todo", "think"):
                if name not in tools:
                    tools.append(name)
        instructions = (
            f"{CODE_TODO_PREFIX}\n\n{GAIA_PROMPT}" if with_todo else GAIA_PROMPT
        )

    settings: ModelSettings = ModelSettings.from_env(
        default_model=args.model or "google/gemma-4-31B-it",
        reasoning_effort=getattr(args, "reasoning_effort", None),
    )
    model: str = args.model or settings.model

    media_provider: MediaProvider | None = None
    if "media_reader" in tools:
        if media_provider_name == "openai":
            media_provider = (
                OpenAIMediaProvider(vision_model=media_model)
                if media_model
                else OpenAIMediaProvider()
            )
        else:
            media_provider = (
                GeminiMediaProvider(model=media_model)
                if media_model
                else GeminiMediaProvider()
            )

    label: str = f"first {args.top_n}" if args.top_n is not None else "all"
    print(f"Loading GAIA level {args.level}: {label} validation tasks...", flush=True)
    tasks: list[GaiaTask] = load_tasks(
        level=args.level,
        top_n=args.top_n,
        include_attachments=not args.exclude_attachments,
    )
    if not tasks:
        raise ValueError("No GAIA tasks were loaded.")

    checkpoint_root: Path = Path(args.output_dir) / f"checkpoints-{uuid4().hex}"
    checkpoint_root.mkdir(parents=True, exist_ok=False)
    usage: TokenUsage = TokenUsage()
    metadata: dict[str, Any] = {
        "model": model,
        "provider": settings.provider,
        "reasoning_effort": settings.reasoning_effort,
        "dataset": "gaia-benchmark/GAIA",
        "split": "validation",
        "level": args.level,
        "top_n": args.top_n,
        "exclude_attachments": args.exclude_attachments,
        "delegate": delegate,
        "worker_max_iterations": worker_max_iterations if delegate else None,
        "sandbox": sandbox_backend,
        "with_media": with_media,
        "with_todo": with_todo,
        "media_provider": media_provider_name if media_provider is not None else None,
        "media_model": media_model,
        "tools": tools,
        "max_iterations": args.max_iterations,
        "max_tokens": args.max_tokens,
        "instructions": compose_react_instructions(
            f"{DEFAULT_ORCHESTRATOR_INSTRUCTIONS}\n\n{instructions}"
            if delegate
            else instructions,
            args.max_iterations,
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
            tool_names=tools,
            instructions=instructions,
            stateful_python=True,
            python_internet=True,
            sandbox_backend=sandbox_backend,  # type: ignore[arg-type]
            delegate=delegate,
            worker_max_iterations=worker_max_iterations,
            max_iterations=args.max_iterations,
            max_tokens=args.max_tokens,
            usage=usage,
            media_provider=media_provider,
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
    metadata["token_usage"] = usage.summary()
    destination: Path = save_results(results, args.output_dir, metadata=metadata)
    print(f"Saved results and traces to {destination}", flush=True)

    result: EvalResult
    for result in results:
        status: str = (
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
        metric: dict[str, Any]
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
    """Parse CLI arguments and run the GAIA evaluation."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Run GAIA validation evaluations."
    )
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--top-n",
        type=positive_int,
        default=None,
        help="Limit number of tasks after filtering (default: all tasks in level).",
    )
    parser.add_argument(
        "--exclude-attachments",
        action="store_true",
        help="Exclude tasks with attached files before selecting tasks.",
    )
    parser.add_argument("--model", help="Override MODEL_NAME.")
    parser.add_argument(
        "--delegate",
        action="store_true",
        help="Run OrchestratorAgent (todo + think + delegate_code) with SubAgents.",
    )
    parser.add_argument(
        "--worker-max-iterations",
        type=positive_int,
        default=8,
        help="Maximum model turns per delegated worker call (default: 8).",
    )
    parser.add_argument(
        "--sandbox",
        choices=("local", "e2b"),
        default="local",
        help="Python sandbox backend: local subprocess (default) or remote E2B.",
    )
    parser.add_argument("--max-iterations", type=positive_int, default=15)
    parser.add_argument("--max-tokens", type=positive_int, default=8192)
    parser.add_argument(
        "--reasoning-effort",
        type=ReasoningEffort,
        choices=list(ReasoningEffort),
        help="Override MODEL_REASONING_EFFORT for the answering model.",
    )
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
        "--judge-model",
        help="Add DeepEval G-Eval semantic grading using this judge model.",
    )
    parser.add_argument(
        "--output-dir", default=".runs/evals", help="Parent directory for saved runs."
    )
    parser.add_argument(
        "--with-media",
        action="store_true",
        help="Enable unified media_reader alongside the selected tools.",
    )
    parser.add_argument(
        "--media-provider",
        choices=("gemini", "openai"),
        default="gemini",
        help="Provider backend for media_reader (default: gemini).",
    )
    parser.add_argument(
        "--media-model",
        help="Override model used by media_reader (implies --with-media).",
    )
    parser.add_argument(
        "--with-todo",
        action="store_true",
        help="Enable todo + think tools and code-first planning instructions.",
    )
    parser.add_argument(
        "--tools",
        nargs="*",
        choices=(
            "run_python",
            "web_search",
            "media_reader",
            "delegate_code",
            "think",
            "todo",
        ),
        default=None,
    )
    args: argparse.Namespace = parser.parse_args()
    if args.delegate and args.tools is not None:
        parser.error("--delegate already defines its tools.")
    if args.tools is None:
        args.tools = ["web_search", "run_python"]

    code: int
    try:
        code = asyncio.run(run(args))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted.\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
