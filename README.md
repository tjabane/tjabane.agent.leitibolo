# Agent harness

A Python agent harness with pluggable LLM clients, sandboxed code execution,
multimodal media understanding, lifecycle hooks, sessions, cross-session
semantic memory, an interactive terminal chat CLI, and a GAIA benchmark
evaluation suite.

## Requirements & setup

Requires Python 3.11 or newer.

```powershell
uv sync
```

Or with standard `venv` + `pip`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Copy [`.env.example`](.env.example) to `.env` and populate the keys you need:

- `HF_TOKEN` — Hugging Face Inference Providers token (default provider).
- `MODEL_NAME` — Hosted chat model ID (defaults to `google/gemma-4-31B-it` for
  Hugging Face, or `gpt-5` for OpenAI).
- `MODEL_PROVIDER` — Hugging Face inference provider routing (`auto` by
  default) or `openai` for OpenAI evaluations.
- `OPENAI_API_KEY` — Required for `OpenAIModelClient`, OpenAI media provider,
  or DeepEval semantic judges.
- `TAVILY_API_KEY` — Required for `WebSearchTool` (`web_search`).
- `GEMINI_API_KEY` — Required for `GeminiMediaProvider` (default backend for
  `MediaTool`).
- `E2B_API_KEY` — Required only when using `E2BSandboxSession` (`--sandbox e2b`).

Run tests and lint checks from the repository root:

```powershell
uv run python -m unittest discover -s tests/unit -t . -v
uv run ruff check .
```

## Architecture

### Agents

- **`Agent`** (`agent_harness.agent.base`): Abstract async interface returning
  `AgentResult` (`Ok(str)` or `Err(str)` plus the recorded `Context`).
- **`ReActAgent`** (`agent_harness.agent.react`): Tool-using ReAct loop with
  turn-budget instructions (`compose_react_instructions`), parallel tool
  execution within a turn, final-turn `tool_choice="none"`, empty-completion
  retries, optional `SessionStore`, and onion-ordered `AgentHook` execution.
- **`OrchestratorAgent`** (`agent_harness.agent.orchestrator`) & **`SubAgent`**
  (`agent_harness.agent.subagent`): Persistent orchestrator (`todo`, `think`,
  and `DelegateTool` / `delegate_code`) that dispatches ephemeral subagents
  sharing a stateful `SandboxSession`.

### Model clients

Both clients implement the async `ModelClient` interface (`agent_harness.llm`)
as async context managers, returning `Ok(ModelResponse)` or `Err(str)`:

- **`HuggingFaceModelClient`**: Uses `AsyncInferenceClient` with retries on
  transient HTTP/network errors, reasoning-effort support, and token usage
  tracking.
- **`OpenAIModelClient`**: Uses the OpenAI Chat Completions API with
  `max_completion_tokens`, strict JSON `response_schema`, reasoning effort, and
  SDK retries.

```python
import asyncio
import os

from agent_harness.agent import ReActAgent
from agent_harness.library.result import Err
from agent_harness.llm import HuggingFaceModelClient
from agent_harness.tools import PythonTool, WebSearchTool


async def main() -> None:
    async with HuggingFaceModelClient(
        model=os.environ.get("MODEL_NAME", "google/gemma-4-31B-it"),
        token=os.environ["HF_TOKEN"],
        provider=os.environ.get("MODEL_PROVIDER", "auto"),
    ) as client:
        agent: ReActAgent = ReActAgent(
            instructions="Answer the user's question accurately.",
            model_client=client,
            tools=[PythonTool(stateful=True, internet=True), WebSearchTool()],
        )
        result = await agent.run("What is 2 + 2?")
        if isinstance(result.result, Err):
            print(f"Error: {result.result.error}")
        else:
            print(result.result.value)


asyncio.run(main())
```

### Tools

- **Sandbox (`agent_harness.tools.sandbox`)**:
  - `SandboxSession`: Backend-agnostic execution contract implemented by
    `LocalSandboxSession` (local subprocess, default) and `E2BSandboxSession`
    (remote E2B Code Interpreter). Supports stateful sessions, file staging,
    and configurable internet access.
  - `PythonTool` (`run_python`): Executes Python snippets against a
    `SandboxSession` (used for math, file parsing such as `.txt`/`.docx`/
    `.xlsx`/`.pptx`/`.pdf`, web fetching, and data processing).
  - `BridgePythonTool`: Exposes host tools (such as `web_search`) as callable
    Python functions inside a sandbox session.
- **Web (`agent_harness.tools.web`)**:
  - `WebSearchTool` (`web_search`): Tavily search with optional 30-day SQLite
    caching via `WebSearchCache`.
- **Media (`agent_harness.tools.media`)**:
  - `MediaTool` (`media_reader`): Unified multimodal inspection tool for
    images, audio, and video (including YouTube URLs), backed by pluggable
    `GeminiMediaProvider` (default) or `OpenAIMediaProvider`.
- **Planning (`agent_harness.tools.planning`)**:
  - `TodoTool` (`todo`): Structured task checklist management.
  - `ThinkTool` (`think`): Explicit scratchpad reasoning tool.

### Hooks, sessions & memory

- **Lifecycle hooks (`agent_harness.hooks`)**: `AgentHook` and `HookRunner`
  provide onion-ordered `before_run` / `after_run`, `before_model` /
  `after_model`, and `before_tool` / `after_tool` hooks across `ReActAgent`
  and `OrchestratorAgent`.
- **Sessions (`agent_harness.sessions`)**: Async `SessionStore` protocol and
  `InMemorySessionStore` for persisting multi-turn conversation history by
  `session_id`.
- **Semantic memory (`agent_harness.memory`)**: Async `MemoryStore` protocol,
  `InMemoryMemoryStore`, and `SemanticMemoryHook` that retrieves relevant
  cross-session memories before a run and extracts new durable facts after a
  run.

## Interactive terminal chat CLI

Start an interactive multi-turn chat session with session persistence and
cross-session semantic memory:

```powershell
uv run agent-harness
# or:
uv run python -m agent_harness --mode orchestrator --provider openai --model gpt-5
```

Options: `--provider {hf,openai}`, `--model MODEL_ID`,
`--mode {react,orchestrator}`, `--max-iterations N`.
In-chat commands: `/new` (start a new session), `/memories` (list saved
memories), `/help`, `/exit` / `/quit`.

## GAIA evaluations

See [the evaluation guide](evals/README.md) for CLI flags, sandbox options,
and DeepEval grading. Recorded benchmark results are tracked in
[the evaluation log](evals/RESULTS.md).

Example full Level 1 run (all 53 validation tasks) using the local sandbox,
code-first + todo instructions, and unified media reader:

```powershell
uv run --env-file .env python -X utf8 -m evals --level 1 --with-media --with-todo --sandbox local --model google/gemma-4-31B-it --max-iterations 15 --max-tokens 8192 --concurrency 5
```

Example orchestrator (`--delegate`) run:

```powershell
uv run --env-file .env python -X utf8 -m evals --level 1 --delegate --with-media --sandbox local --max-iterations 15 --max-tokens 8192 --concurrency 5
```

Every completed run saves `results.json` and `traces.json` under
`.runs/evals/<run_id>/`.

## Project layout

- `src/agent_harness/agent/`: `base.py`, `react.py`, `orchestrator.py`,
  `subagent.py`, `delegate.py`.
- `src/agent_harness/core/`: `context.py` and `messages.py`.
- `src/agent_harness/hooks/`: `AgentHook`, `HookContext`, `HookRunner`.
- `src/agent_harness/llm/`: `types.py`, `usage.py`, and provider clients
  (`hugging_face_client.py`, `openai_client.py`, `model_client.py`).
- `src/agent_harness/memory/`: `store.py` and `hook.py`.
- `src/agent_harness/sessions/`: `store.py`.
- `src/agent_harness/tools/`: `base.py`, `sandbox/`, `web/`, `media/`, and
  `planning/`.
- `src/agent_harness/cli.py`: Interactive terminal chat CLI.
- `evals/`: GAIA dataset loader, agent factory, evaluation runner, DeepEval
  scoring, and JSON report writer.
- `tests/unit/`: Unit tests mirroring `src/agent_harness/` and `evals/`.
- `tmp/`: Historical experiment notes and analysis write-ups (including
  [answer verification notes](tmp/answer-verification-workflow.md)).
- `.runs/` and `data/`: Local evaluation outputs, caches, and attachments
  (ignored by Git).

## Notes & historical references

- [Evaluation log](evals/RESULTS.md): Recorded GAIA benchmark runs across
  iterations and model/harness configurations.
