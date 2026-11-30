"""Run one development evaluation and persist its score and conversation."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from datasets import load_dataset

from agent_harness.agent.agent import Agent
from agent_harness.config import DevEvalConfig, ModelSettings
from agent_harness.library.result import Err
from agent_harness.llm import ModelClient
from agent_harness.tools import MathTool, WebSearchTool


def resolve_dev_eval(config: DevEvalConfig) -> DevEvalConfig:
    """Load a public GAIA task, keeping its reference outside model input."""
    if config.task_id is None:
        return config
    dataset = load_dataset("gaia-benchmark/GAIA", "2023_level1", split="validation")
    for row in dataset:
        if row["task_id"] != config.task_id:
            continue
        if row.get("file_name"):
            raise ValueError(
                "This development runner does not support attachments yet."
            )
        query = row.get("Question")
        answer = row.get("Final answer")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("GAIA task has no question.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("GAIA task has no public reference answer.")
        return replace(config, query=query, expected_answer=answer)
    raise ValueError(
        f"GAIA task {config.task_id!r} was not found in Level 1 validation."
    )


async def run_dev_eval(
    config: DevEvalConfig,
    settings: ModelSettings,
    client: ModelClient,
    output_dir: Path,
) -> tuple[dict, Path]:
    config = resolve_dev_eval(config)
    tool_types = {"math": MathTool, "web_search": WebSearchTool}
    agent = Agent(
        instructions=config.instructions,
        model_client=client,
        tools=[tool_types[name]() for name in config.tools],
        max_iterations=config.max_iterations,
    )
    started = perf_counter()
    result = await agent.run(config.query)
    elapsed = perf_counter() - started
    error = result.result.error if isinstance(result.result, Err) else None
    answer = None if isinstance(result.result, Err) else result.result.value
    passed = answer is not None and answer.strip() == config.expected_answer.strip()
    report = {
        "name": config.name,
        "run_id": result.context.run_id,
        "model": settings.model,
        "provider": settings.provider,
        "config": asdict(config),
        "status": "error" if error is not None else "passed" if passed else "failed",
        "passed": passed,
        "answer": answer,
        "error": error,
        "duration_seconds": elapsed,
        "events": [asdict(event) for event in result.context.events],
    }
    path = output_dir / result.context.run_id / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report, path
