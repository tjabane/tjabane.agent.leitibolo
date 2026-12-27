"""Run GAIA evaluations with ``python -m evals`` from the repository root."""

import argparse
import asyncio
import os
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_harness.agent import DEFAULT_DELEGATOR_INSTRUCTIONS, Agent
from agent_harness.agent.loop import compose_loop_instructions
from agent_harness.llm import ReasoningEffort
from agent_harness.llm.usage import TokenUsage
from evals.config import ModelSettings

from .agent_factory import create_agent
from .evaluator import EvalResult, evaluate
from .gaia import (
    GaiaTask,
    load_audio_tasks,
    load_image_tasks,
    load_non_visual_tasks,
    load_spreadsheet_tasks,
    load_tasks,
    load_video_tasks,
    load_web_visual_tasks,
)
from .observations import CACHE_DAYS, Audit
from .prompts import (
    B04_PREFIX,
    B09_PREFIX,
    CODE_TODO_PREFIX,
    GAIA_PROMPT,
    TODO_PREFIX,
)
from .report import save_results, summarize_results


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


async def run(args: argparse.Namespace) -> int:
    b03: bool = getattr(args, "b03", False)
    b04: bool = getattr(args, "b04", False)
    b09: bool = getattr(args, "b09", False)
    delegate: bool = getattr(args, "delegate", False)
    worker_max_iterations: int = getattr(args, "worker_max_iterations", 8)
    sandbox_backend: str = getattr(args, "sandbox", "local")
    audio: bool = getattr(args, "audio", False)
    video: bool = getattr(args, "video", False)
    vision_model: str | None = getattr(args, "vision_model", None)
    vision_provider: str | None = getattr(args, "vision_provider", None)
    with_vision: bool = getattr(args, "with_vision", False) or bool(vision_model)
    with_todo: bool = (
        getattr(args, "with_todo", False) or delegate or "todo" in (args.tools or [])
    )
    use_sandbox: bool = b03 or b04 or b09 or delegate
    stateful_python: bool = use_sandbox or (
        (audio or video) and "run_python" in (args.tools or [])
    )
    code_first: bool = b04 or audio or video
    instructions: str = f"{B04_PREFIX}\n\n{GAIA_PROMPT}" if code_first else GAIA_PROMPT
    if delegate:
        instructions = GAIA_PROMPT
        args.tools = ["todo", "delegate_code"]
        if with_vision:
            args.tools.append("media_reader")
        if audio:
            args.tools.append("audio_transcriber")
        if video:
            args.tools.append("video_reader")
    elif b09:
        instructions = f"{B09_PREFIX}\n\n{GAIA_PROMPT}"
        args.tools = ["run_python"]
    elif use_sandbox:
        args.tools = ["web_search", "run_python"]
        if with_vision:
            args.tools.append("media_reader")
        if with_todo:
            args.tools.append("todo")
    else:
        if with_vision and "media_reader" not in args.tools:
            args.tools = [*args.tools, "media_reader"]
        if with_todo and "todo" not in args.tools:
            args.tools = [*args.tools, "todo"]
    if with_todo and not delegate:
        if code_first:
            instructions = f"{CODE_TODO_PREFIX}\n\n{GAIA_PROMPT}"
        else:
            instructions = f"{TODO_PREFIX}\n\n{instructions}"
    settings: ModelSettings
    if audio or video:
        settings = ModelSettings(
            model=args.model or "gpt-5.4-mini",
            provider="openai",
            token=os.environ.get("OPENAI_API_KEY") or None,
            reasoning_effort=getattr(args, "reasoning_effort", None),
        )
    else:
        settings = ModelSettings.from_env(
            default_model=args.model or "google/gemma-4-31B-it",
            reasoning_effort=getattr(args, "reasoning_effort", None),
        )
    model: str = args.model or settings.model
    vision_settings: ModelSettings | None = None
    if vision_model:
        resolved_vision_provider: str = vision_provider or "openai"
        vision_settings = ModelSettings(
            model=vision_model,
            provider=resolved_vision_provider,
            token=os.environ.get(
                "OPENAI_API_KEY" if resolved_vision_provider == "openai" else "HF_TOKEN"
            )
            or None,
        )
    non_visual: bool = getattr(args, "non_visual", False)
    spreadsheets: bool = getattr(args, "spreadsheets", False)
    web_visual: bool = getattr(args, "web_visual", False)
    images: bool = getattr(args, "images", False)
    tasks: list[GaiaTask]
    if spreadsheets:
        print(
            "Loading Level 1 visual spreadsheet validation tasks (Q10, Q28)...",
            flush=True,
        )
        tasks = load_spreadsheet_tasks(args.top_n)
    elif web_visual:
        print(
            "Loading Level 1 web-visual validation tasks (Q14, Q44)...",
            flush=True,
        )
        tasks = load_web_visual_tasks(args.top_n)
    elif images:
        print(
            "Loading Level 1 static image validation tasks (Q17, Q22)...",
            flush=True,
        )
        tasks = load_image_tasks(args.top_n)
    elif audio:
        print(
            "Loading GAIA audio validation tasks (L1 Q31, Q45 and L2 Q27)...",
            flush=True,
        )
        tasks = load_audio_tasks(args.top_n)
    elif video:
        print(
            "Loading Level 1 video validation tasks (Q5, Q27, Q34)...",
            flush=True,
        )
        tasks = load_video_tasks(args.top_n)
    elif non_visual:
        print("Loading non-visual GAIA Level 1 validation tasks...", flush=True)
        tasks = load_non_visual_tasks(args.top_n)
    else:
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

    checkpoint_root: Path = Path(args.output_dir) / f"checkpoints-{uuid4().hex}"
    checkpoint_root.mkdir(parents=True, exist_ok=False)
    audit_path: Path = checkpoint_root / "web-audit.jsonl"
    audit_path.touch()
    audit: Audit = Audit(getattr(args, "web_mode", "controlled"), audit_path)
    usage: TokenUsage = TokenUsage()
    metadata: dict[str, Any] = {
        "web_mode": audit.mode,
        "cache_days": CACHE_DAYS,
        "audit_path": str(audit_path),
        "model": model,
        "provider": settings.provider,
        "reasoning_effort": settings.reasoning_effort,
        "dataset": "gaia-benchmark/GAIA",
        "split": "validation",
        "level": args.level,
        "top_n": args.top_n,
        "exclude_attachments": args.exclude_attachments,
        "non_visual": non_visual,
        "spreadsheets": spreadsheets,
        "web_visual": web_visual,
        "images": images,
        "audio": audio,
        "video": video,
        "with_vision": with_vision,
        "with_todo": with_todo,
        "vision_model": vision_settings.model if vision_settings else None,
        "vision_provider": vision_settings.provider if vision_settings else None,
        "tools": args.tools,
        "b03": b03,
        "b04": b04,
        "b09": b09,
        "delegate": delegate,
        "worker_max_iterations": worker_max_iterations if delegate else None,
        "sandbox": sandbox_backend,
        "max_iterations": args.max_iterations,
        "max_tokens": args.max_tokens,
        "instructions": compose_loop_instructions(
            f"{DEFAULT_DELEGATOR_INSTRUCTIONS}\n\n{instructions}"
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
            tool_names=args.tools,
            instructions=instructions,
            stateful_python=stateful_python,
            python_internet=stateful_python,
            sandbox_backend=sandbox_backend,  # type: ignore[arg-type]
            bridge=b09,
            delegate=delegate,
            worker_max_iterations=worker_max_iterations,
            max_iterations=args.max_iterations,
            max_tokens=args.max_tokens,
            audit=audit,
            usage=usage,
            vision_settings=vision_settings,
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
    metadata["web_audit"] = audit.summary()
    metadata["token_usage"] = usage.summary()
    destination: Path = save_results(results, args.output_dir, metadata=metadata)
    print(f"Web audit: {audit_path} {metadata['web_audit']['counts']}")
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
    experiment: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    experiment.add_argument(
        "--delegate",
        action="store_true",
        help=(
            "CodeDelegator + PTC preset: Persistent Delegator (todo + "
            "delegate_code) dispatching ephemeral PTC workers on a shared "
            "persistent Python sandbox."
        ),
    )
    experiment.add_argument(
        "--b09",
        action="store_true",
        help="Expose host web functions inside persistent Python.",
    )
    experiment.add_argument(
        "--b04",
        action="store_true",
        help="Use B03 tools with code-first guidance before the GAIA prompt.",
    )
    experiment.add_argument(
        "--b03",
        action="store_true",
        help="Use Tavily and a fresh internet-enabled Python sandbox per task.",
    )
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--top-n",
        type=positive_int,
        help=(
            "Limit after filtering (all matching for --non-visual/--spreadsheets, "
            "otherwise 5)."
        ),
    )
    selection: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--non-visual",
        action="store_true",
        help="Select the 44 Level 1 tasks (non-visual plus Q10/Q28; default).",
    )
    selection.add_argument(
        "--spreadsheets",
        action="store_true",
        help="Select the 2 Level 1 visual spreadsheet tasks (Q10, Q28).",
    )
    selection.add_argument(
        "--web-visual",
        action="store_true",
        help="Select the 2 Level 1 web-visual layout tasks (Q14, Q44).",
    )
    selection.add_argument(
        "--images",
        action="store_true",
        help="Select the 2 Level 1 static image tasks (Q17, Q22).",
    )
    selection.add_argument(
        "--audio",
        action="store_true",
        help=(
            "Select the 3 GAIA audio tasks (L1 Q31, Q45 and L2 Q27) with "
            "run_python, todo, and audio_transcriber on OpenAI gpt-5.4-mini."
        ),
    )
    selection.add_argument(
        "--video",
        action="store_true",
        help=(
            "Select the 3 Level 1 video tasks (Q5, Q27, Q34) with web_search, "
            "run_python, todo, and video_reader on OpenAI gpt-5.4-mini."
        ),
    )
    selection.add_argument(
        "--all-modalities",
        action="store_true",
        help="Include visual and multimedia tasks in the selection.",
    )
    selection.add_argument(
        "--exclude-attachments",
        action="store_true",
        help="Exclude tasks with files before selecting the first N questions.",
    )
    parser.add_argument("--model", help="Override MODEL_NAME.")
    parser.add_argument(
        "--web-mode",
        choices=("unrestricted", "controlled"),
        default="controlled",
        help="Remove flagged web sources by default. Both modes audit matches.",
    )
    parser.add_argument(
        "--judge-model",
        help="Add DeepEval G-Eval semantic grading using this judge model.",
    )
    parser.add_argument(
        "--output-dir", default=".runs/evals", help="Parent directory for saved runs."
    )
    parser.add_argument("--max-iterations", type=positive_int, default=10)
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
    parser.add_argument("--max-tokens", type=positive_int, default=2048)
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
        "--with-vision",
        action="store_true",
        help="Enable the host media_reader tool alongside the selected preset/tools.",
    )
    parser.add_argument(
        "--vision-model",
        help="Override model used by media_reader (implies --with-vision).",
    )
    parser.add_argument(
        "--vision-provider",
        help="Provider for --vision-model (default: openai).",
    )
    parser.add_argument(
        "--with-todo",
        action="store_true",
        help="Enable the todo checklist tool and enforce task breakdown in the prompt.",
    )
    parser.add_argument(
        "--tools",
        nargs="*",
        choices=(
            "math",
            "run_python",
            "run_shell",
            "web_search",
            "exa_search",
            "web_browse",
            "file_reader",
            "media_reader",
            "audio_transcriber",
            "video_reader",
            "delegate_code",
            "todo",
        ),
        default=None,
    )
    args: argparse.Namespace = parser.parse_args()
    if (args.b03 or args.b04 or args.b09 or args.delegate) and args.tools is not None:
        parser.error("The selected experiment already defines its tools.")
    if args.b09 and (args.with_vision or args.vision_model or args.with_todo):
        parser.error(
            "--b09 exposes only run_python and cannot combine extra host tools."
        )
    if args.non_visual and args.level != 1:
        parser.error("--non-visual requires --level 1")
    if args.spreadsheets and args.level != 1:
        parser.error("--spreadsheets requires --level 1")
    if args.web_visual and args.level != 1:
        parser.error("--web-visual requires --level 1")
    if args.images and args.level != 1:
        parser.error("--images requires --level 1")
    if args.video and args.level != 1:
        parser.error("--video requires --level 1")
    args.non_visual = (
        not args.spreadsheets
        and not args.web_visual
        and not args.images
        and not args.audio
        and not args.video
        and args.level == 1
        and not args.all_modalities
        and not args.exclude_attachments
    )
    if (
        args.top_n is None
        and not args.non_visual
        and not args.spreadsheets
        and not args.web_visual
        and not args.images
        and not args.audio
        and not args.video
    ):
        args.top_n = 5
    if args.tools is None:
        if args.audio:
            args.tools = ["run_python", "todo", "audio_transcriber"]
        elif args.video:
            args.tools = ["web_search", "run_python", "todo", "video_reader"]
        else:
            args.tools = ["math", "web_search"]
            if args.non_visual or args.spreadsheets or args.web_visual or args.images:
                args.tools.extend(["web_browse", "file_reader"])
            if args.images:
                args.tools.append("media_reader")
    try:
        code = asyncio.run(run(args))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted.\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
