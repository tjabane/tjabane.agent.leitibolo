"""Command-line entry point."""

import argparse
import asyncio
from pathlib import Path

from agent_harness.config import DevEvalConfig, ModelSettings
from agent_harness.dev_eval import resolve_dev_eval, run_dev_eval
from agent_harness.llm import HuggingFaceModelClient


async def _evaluate(args: argparse.Namespace, config: DevEvalConfig) -> int:
    settings = ModelSettings.from_env(default_model=config.model)
    async with HuggingFaceModelClient(
        model=settings.model,
        provider=settings.provider,
        token=settings.token,
        max_tokens=config.max_tokens,
    ) as client:
        report, path = await run_dev_eval(config, settings, client, args.output_dir)
    print(f"{report['status'].upper()}: {config.name}")
    expected = report["config"]["expected_answer"]
    print(f"Answer: {report['answer']!r}; expected: {expected!r}")
    if report["error"] is not None:
        print(f"Error: {report['error']}")
    print(f"Report: {path}")
    return 0 if report["passed"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agent harness and development evaluations."
    )
    commands = parser.add_subparsers(dest="command")
    evaluate = commands.add_parser("eval", help="Run one development evaluation.")
    evaluate.add_argument(
        "--config", type=Path, default=Path("evals/dev/marathon.yaml")
    )
    evaluate.add_argument("--output-dir", type=Path, default=Path(".runs/dev"))
    evaluate.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    try:
        config = DevEvalConfig.load(args.config)
        if args.dry_run:
            config = resolve_dev_eval(config)
            settings = ModelSettings.from_env(default_model=config.model)
            print(f"READY: {config.name}")
            print(f"Model: {settings.model}; provider: {settings.provider}")
            print(f"Query: {config.query}")
            print(f"Expected answer: {config.expected_answer!r}")
            print("No model request was made.")
            return
        exit_code = asyncio.run(_evaluate(args, config))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    raise SystemExit(exit_code)
