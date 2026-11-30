# Agent harness

A Python project scaffold for a reusable agent harness and GAIA evaluations.
The agent runtime supports tool calls and hosted Hugging Face chat models.
The dataset adapter and evaluation pipeline are placeholders.

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m agent_harness --help
```

The installed CLI is also available as `agent-harness`.

## Hugging Face models

The client uses Hugging Face Inference Providers through `AsyncInferenceClient`.
Choose a hosted chat model; when using tools, its provider must support tool calls.
Create a Hugging Face token with Inference Providers permission, then export it and
the model ID in PowerShell:

```powershell
$env:HF_TOKEN = "your-hugging-face-token"
$env:MODEL_NAME = "your-org/your-hosted-chat-model"
```

`.env.example` lists these settings; `.env` files are not loaded automatically.
Use the client with the existing agent:

```python
import asyncio
import os

from agent_harness.agent.agent import Agent
from agent_harness.library.result import Err
from agent_harness.llm import HuggingFaceModelClient


async def main() -> None:
    async with HuggingFaceModelClient(
        model=os.environ["MODEL_NAME"],
        token=os.environ["HF_TOKEN"],
        provider=os.environ.get("MODEL_PROVIDER", "auto"),
    ) as client:
        agent = Agent("Answer the user's question.", client, tools=[])
        result = await agent.run("What is 2 + 2?")
        if isinstance(result.result, Err):
            print(f"Error: {result.result.error}")
        else:
            print(result.result.value)


asyncio.run(main())
```

`generate()` returns `Ok(ModelResponse)` or `Err(str)`. It retries timeouts,
connection errors, and HTTP 408/429/500/502/503/504 failures up to twice by default,
with exponential backoff and jitter. Authentication errors, invalid requests, and
malformed responses fail immediately. Server retry delays above the configured
30-second wait limit return an error instead of retrying early. Configure
`max_retries`, `retry_delay`, `max_retry_delay`, `timeout`, and `max_tokens` on the
client. Cancellation propagates to the caller.

Run the offline tests and lint checks with:

```powershell
uv run python -m unittest discover -s tests/unit -t . -v
uv run ruff check .
```

Unit tests mirror the modules they exercise: `src/agent_harness/` maps to
`tests/unit/agent_harness/`, and `evals/` maps to `tests/unit/evals/`.
Use `-t .` for discovery so test packages are imported under `tests.unit`.

## Web search tool

`WebSearchTool` implements `web_search` using the Tavily Search API. Export
`TAVILY_API_KEY` in your shell, or pass `api_key` to its constructor:

```python
from agent_harness.tools import WebSearchTool

agent = Agent("Search the web when needed.", client, tools=[WebSearchTool()])
```

The tool returns JSON containing source titles, URLs, and relevant snippets.
Search failures are raised for the agent to wrap in `Err` tool results. The
marathon dev eval enables both web search and the math calculator.

The `MathTool` calculator can also be supplied through `tools=[MathTool()]` after
importing it from `agent_harness.tools`. It supports arithmetic, parentheses,
`abs`, `sqrt`, `round`, `pi`, and `e`. Expressions are parsed as arithmetic rather
than executed as Python code, and expression size and numeric range are bounded.
Results use normal Python integer/float arithmetic; `round` uses ties-to-even.

## Layout

- `src/agent_harness/agent/`: agent, context, events, and message types.
- `src/agent_harness/llm/`: LLM client and request/response types.
- `src/agent_harness/agent/tool.py`: tool definitions and execution contract.
- `src/agent_harness/tools/web_search.py`: Tavily web search tool implementation.
- `src/agent_harness/tools/math.py`: arithmetic calculator tool implementation.
- `src/agent_harness/sessions/`: persistence and lifecycle events.
- `evals/gaia/`: dataset loading, evaluation execution, scoring, and reporting.
- `evals/dev/`: basic development evaluation config and run instructions.
- `tests/`: unit and integration tests.
- `data/gaia/`: local dataset and attachments; ignored by Git.
- `.runs/gaia/`: local predictions, traces, scores, and reports; ignored by Git.

See [the GAIA evaluation guide](evals/gaia/README.md) for implementation boundaries.

For a basic runnable evaluation, see [development evaluations](evals/dev/README.md).
Check the default config with `uv run agent-harness eval --dry-run`, then run it
with `uv run agent-harness eval` using your `HF_TOKEN`. The default eval selects
the GAIA marathon question and `google/gemma-4-31B-it`;
`MODEL_NAME` can override the model. Use `--config evals/dev/basic.yaml` for the
original arithmetic check.
