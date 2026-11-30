"""Run one development evaluation and persist its score and conversation."""

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from agent_harness.agent.agent import Agent
from agent_harness.config import DevEvalConfig, ModelSettings
from agent_harness.library.result import Err
from agent_harness.llm import ModelClient


async def run_dev_eval(
    config: DevEvalConfig,
    settings: ModelSettings,
    client: ModelClient,
    output_dir: Path,
) -> tuple[dict, Path]:
    agent = Agent(
        instructions=config.instructions,
        model_client=client,
        tools=[],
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
