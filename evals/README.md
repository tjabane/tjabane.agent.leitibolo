# Evaluation guide

Recorded benchmark runs are listed in [the evaluation log](RESULTS.md).

Pipeline: dataset (`evals/gaia.py`) → agent execution (`evals/evaluator.py`) →
DeepEval scoring (`evals/scoring.py`, `evals/metrics.py`) → JSON reports
(`evals/report.py`).

## Running from the command line

Run from the repository root. Use `-X utf8` on Windows so DeepEval's Unicode
console output renders cleanly.

```powershell
# Quick smoke run (first 5 Level 1 tasks)
uv run --env-file .env python -X utf8 -m evals --top-n 5

# Full Level 1 (all 53 validation tasks) with code-first + todo + media_reader
uv run --env-file .env python -X utf8 -m evals --level 1 --with-media --with-todo --sandbox local --model google/gemma-4-31B-it --max-iterations 15 --max-tokens 8192 --concurrency 5

# Orchestrator + delegated subagents (--delegate)
uv run --env-file .env python -X utf8 -m evals --level 1 --delegate --with-media --sandbox local --max-iterations 15 --max-tokens 8192 --concurrency 5
```

Run `uv run python -m evals --help` for the complete flag reference.

### Key CLI options

- `--level {1,2,3}` *(default `1`)*: GAIA 2023 validation difficulty level.
- `--top-n N`: Limit to the first `N` tasks after filtering (default: all tasks
  in the level). Local attachment paths are resolved automatically from the
  Hugging Face cache when available.
- `--exclude-attachments`: Skip tasks with attached files before `--top-n`.
- `--delegate`: Run `OrchestratorAgent` (`todo`, `think`, `delegate_code`, plus
  optional `media_reader`) with ephemeral `SubAgent` workers over a shared
  stateful sandbox (`--worker-max-iterations`, default `8`).
- `--sandbox {local,e2b}` *(default `local`)*: Python sandbox backend
  (`local` subprocess or remote E2B).
- `--with-media`, `--media-provider {gemini,openai}`, `--media-model MODEL`:
  Enable unified `media_reader` (`MediaTool`) backed by `GeminiMediaProvider`
  (default) or `OpenAIMediaProvider`.
- `--with-todo`: Enable `todo` and `think` tools with `CODE_TODO_PREFIX`
  planning instructions.
- `--tools [...]`: Explicit tool selection when not using `--delegate`
  (`run_python`, `web_search`, `media_reader`, `delegate_code`, `think`,
  `todo`; default `web_search run_python`). Pass `--tools` with no names to
  disable all tools.
- `--model MODEL`, `--max-iterations N` *(default `15`)*, `--max-tokens N`
  *(default `8192`)*, `--reasoning-effort {none,minimal,low,medium,high,xhigh,max}`.
- `--concurrency N` *(default `1`)* and `--grading-concurrency N` *(default `1`)*.
- `--judge-model MODEL`: Add DeepEval `GEval` semantic grading alongside
  deterministic `Answer Match`.
- `--output-dir PATH` *(default `.runs/evals`)*: Parent directory for saved runs.

## Web search cache

`WebSearchTool` caches successful Tavily searches for 30 days in
`.runs/cache/web_search.sqlite3` via `WebSearchCache`. Pass
`web_search_cache_path=None` to `create_agent()` to disable caching.

## DeepEval grading & outputs

DeepEval runs the local deterministic `Answer Match` metric (`evals/scoring.py`,
policy `gaia-compatible-v1`, extraction `final-answer-line-v2`), matching the
official GAIA scorer rules:

- Numbers are compared as floats (stripping `$`, `%`, and grouping commas).
- Ordered lists split on `,` or `;`, comparing numeric items numerically and
  preserving punctuation in text items.
- Plain text ignores whitespace, ASCII punctuation, and case.

Adding `--judge-model` runs DeepEval `GEval` semantic scoring separately;
headline accuracy and the CLI exit code (`0` = all passed, `1` = any wrong /
error / unscored, `2` = configuration error) always use deterministic
`Answer Match`.

Each completed run writes `results.json` and `traces.json` under
`.runs/evals/<run_id>/`. Completed task executions are checkpointed before
grading under `checkpoints-<id>/`, and final reports preserve input task order
even under `--concurrency N`.

## Programmatic usage

```python
from contextlib import AbstractAsyncContextManager

from agent_harness.agent import Agent
from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.evaluator import EvalResult, evaluate
from evals.gaia import GaiaTask, load_tasks


async def run_parallel() -> list[EvalResult]:
    tasks: list[GaiaTask] = load_tasks(level=1, top_n=5)
    settings: ModelSettings = ModelSettings.from_env()

    def worker_agent() -> AbstractAsyncContextManager[Agent]:
        return create_agent(settings, max_tokens=8192)

    return await evaluate(tasks, agent_factory=worker_agent, concurrency=4)
```
