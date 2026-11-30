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
uv run python -m unittest discover -s tests/unit -v
uv run ruff check .
```

## Layout

- `src/agent_harness/agent/`: agent, context, events, and message types.
- `src/agent_harness/llm/`: LLM client and request/response types.
- `src/agent_harness/agent/tool.py`: tool definitions and execution contract.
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
the GAIA marathon question and `meta-models/Muse-Glimmer-30B`;
`MODEL_NAME` can override the model. Use `--config evals/dev/basic.yaml` for the
original arithmetic check.
