# Agent harness

A Python project scaffold for a reusable agent harness and GAIA evaluations.
The agent runtime supports tool calls and hosted Hugging Face chat models.
GAIA evaluations load dataset tasks, run the agent, and score extracted answers.

**B01 is the standard evaluation and experiment reference.** See the
[session handoff](evals/HANDOFF.md) to resume the offline review.

## GAIA Level 1 target

Our primary engineering target is **at least 70% accepted success** (30 of 42
attempts), alongside **at least 80% raw accuracy** (34 of 42). Both rates use
all attempts, including errors. Acceptance requires a correct answer and a
passing [behaviour review](evals/capabilities/README.md). Failed or unresolved
reviews receive no acceptance credit. Aim for zero confirmed benchmark reliance,
fabricated evidence, unjustified repeated calls or correct answers with failed
behaviour, and fewer than 5% of attempts exhausting the turn budget.

The [tagged cohort](evals/capabilities/level_1.csv) includes text and structured
data, including five file tasks. It excludes multimedia and visual interpretation
(Q5, Q10, Q14, Q17, Q22, Q27, Q28, Q31, Q34, Q44 and Q45). These targets apply
to this subset only. After setup, run the full cohort with Tavily and Gemma using

```powershell
uv run --env-file .env python -X utf8 -m evals --model google/gemma-4-31B-it
```

The default CLI run now uses **42 questions** and spends inference and search
credits. Add `--top-n 5` for a smaller run. Level 1 defaults to `--non-visual`
with math, Tavily search, web browsing and file reading. Missing local attachment
paths are checked against the Hugging Face cache. Use `--all-modalities` for
the mixed cohort or `--exclude-attachments` for tasks without files.
Controlled filtering removes likely benchmark solutions from search and
browsing by default. Use `--web-mode unrestricted` to reproduce B00.
Both modes record an evaluator-only audit. Behaviour review is
manual. See the [hypothesis notebook](evals/HYPOTHESES.md) and
[paired run instructions](evals/README.md#paired-web-baselines).

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m evals --help
```

Run evaluation commands from the repository root.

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

## OpenAI models

`OpenAIModelClient` implements the same async `ModelClient` interface using the
OpenAI Chat Completions API. Export `OPENAI_API_KEY`, then import the client from
`agent_harness.llm` and construct `OpenAIModelClient(model="gpt-5")`. Use it as an
async context manager to close HTTP connections after the run.

The client supports conversation history, function calls, refusals, completion
limits, and strict JSON schemas through `ModelRequest.response_schema`. SDK
retries handle transient errors; cancellation propagates. Its `max_tokens`
setting maps to `max_completion_tokens`, which includes reasoning tokens.

For evaluation agents, set `MODEL_PROVIDER=openai` and `MODEL_NAME=gpt-5-mini`
(or another OpenAI model ID). Use `--max-tokens 8192` to allow room for reasoning
and final output. Hugging Face agents continue to use their existing provider
configuration and `HF_TOKEN`.

## File reading

`FileReaderTool` supports `.txt`, `.py`, `.docx`, `.xlsx`, and `.pptx` files.
Python source is read as plain text without execution.
Plain-text files preserve spaces, tabs, blank lines, and original line endings.
Text must be UTF-8 (with or without a BOM), or UTF-16/32 with a BOM.
PowerPoint output groups text and tables under `Slide: 1`, `Slide: 2`, and so on,
including empty slides and text inside grouped shapes. Shapes follow stored
presentation order, and table columns are separated by tabs. PowerPoint images,
speaker notes, and legacy `.ppt` files are not extracted.

## Image reading

`ModelClient.read_image(ImageRequest(...))` describes an image through
the configured model. Both `OpenAIModelClient` and `HuggingFaceModelClient`
support image input; choose a model and provider that accept images. Image
requests contain bytes, a MIME type, and a prompt, separate from conversation
messages. `UserMessage` remains text-only.

`ImageReaderTool` accepts a caller-owned `ModelClient`, reads local images,
and converts Pillow-supported formats to PNG before requesting a description.
Animated and multipage images use the first frame/page. It can use a separate
vision model from the main agent, and tests can inject a fake `ModelClient`.

```python
from agent_harness.llm import OpenAIModelClient
from agent_harness.tools import ImageReaderTool

async with OpenAIModelClient(model="gpt-5") as vision_client:
    tool: ImageReaderTool = ImageReaderTool(model_client=vision_client)
    description: str = await tool.execute(file_path="image.jpg")
```

The caller manages the client's lifetime. The agent awaits asynchronous tools
on its event loop and continues running synchronous tools on worker threads.

## Web search tool

`ExaSearchTool` provides `exa_search` using the Exa Search API. Set
`EXA_API_KEY` in your environment or `.env`, or pass `api_key` to its constructor.
Import it from `agent_harness.tools` and add it to the agent's tools. It returns
source titles, URLs, and highlights as content excerpts. No additional package
is required. Enable it for evaluations with:

```powershell
uv run --env-file .env python -X utf8 -m evals --model google/gemma-4-31B-it --level 1 --top-n 10 --tools math exa_search web_browse file_reader
```

Evaluations share a 30-day web cache, with Exa entries separated
from Tavily entries. Direct instances can opt in with
`ExaSearchTool(cache=WebSearchCache(path))`. Select `exa_search` explicitly
in the tool list to use Exa.

`WebSearchTool` implements `web_search` using the Tavily Search API. Export
`TAVILY_API_KEY` in your shell, or pass `api_key` to its constructor:

```python
from agent_harness.tools import WebSearchTool

agent = Agent("Search the web when needed.", client, tools=[WebSearchTool()])
```

The tool returns JSON containing source titles, URLs, and relevant snippets.
Evaluation runs reuse successful searches and pages for 30 days through a persistent
SQLite cache at `.runs/cache/web_search.sqlite3`. Directly constructed tools can
opt in using `WebSearchTool(cache=WebSearchCache(path))`, importing both classes
from `agent_harness.tools`. See the evaluation guide for cache configuration.
Search failures are raised for the agent to wrap in `Err` tool results. The
GAIA eval factory enables both web search and the math calculator by default.

The `MathTool` calculator can also be supplied through `tools=[MathTool()]` after
importing it from `agent_harness.tools`. It supports arithmetic, parentheses,
`abs`, `sqrt`, `round`, `pi`, and `e`. Expressions are parsed as arithmetic rather
than executed as Python code, and expression size and numeric range are bounded.
Results use normal Python integer/float arithmetic; `round` uses ties-to-even.

## Gemma performance checkpoints

Record new checkpoints here as the harness changes, keeping earlier results for
comparison. These are development observations on selected GAIA validation tasks,
not scores for the full benchmark.

### 2026-11-30: initial baseline

Model: `google/gemma-4-31B-it`, hosted through Hugging Face Inference Providers
(not local inference). Provider selection was not recorded with the results.

| Run | Task selection | Prompt and scoring | Passed | Wrong | Agent errors |
| --- | --- | --- | --- | --- | --- |
| Initial smoke run | First 5 Level 1 validation tasks | Generic prompt; whitespace-trimmed exact match | 0/5 | 5 | 0 |
| GAIA prompt run | Same first 5 tasks | GAIA prompt; final-answer extraction; whitespace-trimmed exact match | 4/5 | 1 | 0 |
| Attachment-free baseline | First 10 Level 1 validation tasks without attachments | Same GAIA prompt and scoring | **5/10 (50%)** | 5 | 0 |

Settings for the attachment-free baseline:

- Dataset: `gaia-benchmark/GAIA`, configuration `2023_level1`, split `validation`.
- Selection: exclude rows with either `file_name` or `file_path`, then take the
  first 10 in dataset order. These were positions 1–7, 9, 11, and 12 in the
  unfiltered split. The dataset revision was not pinned.
- Instructions: [GAIA system prompt](evals/prompts.py), with the agent's existing
  remaining-turn and final-turn instructions appended when tools are enabled.
- Tools: `web_search` (Tavily) and `math`, executed sequentially.
- Limits: 10 model turns per question; 2048 generated tokens per model response.
- Scoring: extract the last `FINAL ANSWER:` line, remove Markdown bold markers,
  trim surrounding whitespace, then compare exactly. No case normalization or
  unit conversion. This is not the official GAIA scorer.

Results for the ten selected tasks:

| # | Task ID | Topic | Outcome | Recorded observation |
| --- | --- | --- | --- | --- |
| 1 | `e1fc63a2-da7a-432f-be78-7c4a95598703` | Moon marathon | Fail | Returned `17000`; reference is `17` in thousands of hours. |
| 2 | `8e867cd7-cff9-4e6c-867a-ff5ddc2550be` | Mercedes Sosa albums | Pass | Extracted answer matched. |
| 3 | `ec09fa32-d03f-4bf8-84b0-1f16922c3ae4` | Ping-pong puzzle | Fail | Returned `100`; reference is `3`. |
| 4 | `5d0080cb-90d7-4712-bc33-848150e917d3` | Fish-bag volume | Pass | Extracted answer matched. |
| 5 | `a1e91b78-d3d8-4675-bb8d-62741b4b68a6` | Bird video | Pass | Extracted answer matched. |
| 6 | `46719c30-f4c3-4cad-be07-d5cb21eee6bb` | Research-paper title | Fail | Returned a different paper title. |
| 7 | `4b6bb5f7-f634-410e-815d-e673ab7f8632` | Doctor Who location | Fail | Returned `INT. THE CASTLE - DAY`; reference is `THE CASTLE`. |
| 8 | `2d83110e-a098-4ebb-9987-066c06fa42d0` | Reversed instruction | Fail | Returned `right`; reference is `Right` (case-only mismatch). |
| 9 | `27d5d136-8563-469e-92bf-fd103c28b57c` | Logic equivalence | Pass | Pass status printed; answer was not captured before the reporting error. |
| 10 | `dc28cf18-6431-458b-83ef-64b3ce566c10` | Potato calculation | Pass on rerun | Only this task was rerun to recover its unreported outcome. |

The ten-task batch finished evaluation, but a Windows console encoding error
interrupted printing during task 9. The reported **5/10 combines the first nine
logged outcomes with a separate rerun of task 10**; it is not a completely
preserved single-run report. No agent execution or output-limit errors were
reported among these recorded outcomes. Full traces, token usage, and cost were
not saved for these runs.

These are individual observations, not repeated-run averages. The Moon task
returned `17` in the five-task GAIA-prompt run and `17000` in the ten-task run.
Future comparisons should keep task IDs, model, prompt, scoring, and limits fixed,
record the code and dataset revisions, and distinguish scorer changes from agent
improvements. Add each new checkpoint with its changes, results, and any available
timing, token usage, and saved trace locations.

Reproduce the ten-task selection with the same limits (UTF-8 avoids the observed
Windows reporting failure):

```powershell
uv run --env-file .env python -X utf8 -m evals --model google/gemma-4-31B-it --level 1 --top-n 10 --exclude-attachments --max-iterations 10 --max-tokens 2048
```

## Parallel evaluations

Every completed evaluation also saves a standalone `trace.html` beside its JSON
reports. Open it in a browser to filter tasks by outcome, search recorded content,
compare answers, and expand tool calls with their paired results. Search sources
are displayed as readable excerpts with links; raw events and grading details
remain available. The viewer works offline without a server or external assets.

Generate a viewer for an older saved run without rerunning the agent:

```powershell
uv run python -m evals.view .runs/evals/RUN_ID
```

Evaluations support `--concurrency N` (default: 1) to run independent tasks with
separate worker clients. Completed executions are checkpointed before grading,
and final reports retain input order. See the
[evaluation guide](evals/README.md#evaluating-a-dataset) for concurrency, grading,
and interruption behavior.

## Layout

- `src/agent_harness/agent/`: agent, context, events, and message types.
- `src/agent_harness/llm/clients/`: model interface and provider implementations
  (`model_client.py`, `hugging_face_client.py`, and `openai_client.py`).
- `src/agent_harness/llm/types.py`: shared model request/response types.
- `src/agent_harness/agent/tool.py`: tool definitions and execution contract.
- `src/agent_harness/tools/web_search.py`: Tavily web search tool implementation.
- `src/agent_harness/tools/math.py`: arithmetic calculator tool implementation.
- `src/agent_harness/sessions/`: persistence and lifecycle events.
- `evals/`: GAIA dataset loading, agent factory, evaluation execution, and scoring.
- `evals/config.py`: evaluation model settings read from the environment.
- `tests/`: unit and integration tests.
- `data/gaia/`: local dataset and attachments; ignored by Git.
- `.runs/gaia/`: local predictions, traces, scores, and reports; ignored by Git.

The agent accepts an optional `policy=AgentPolicy()` in its constructor. Its
`amend_instructions` method is called once during construction; the default policy
appends the total model-turn budget, including the final answer, and asks the
model to verify evidence, source requirements, calculations, units, rounding,
and answer scope against the question before submitting. The amended instructions are
sent each turn, without a countdown. On the final allowed model turn, the policy
appends a reminder to return the best supported answer from available evidence
and state any evidence limitations. Tools remain available
through the final allowed iteration; reaching the limit without an answer returns
an error. Historical baselines above included additional per-turn instructions
and a forced final-answer turn, since removed.

The agent returns completed responses directly. The experimental separate LLM
verifier was removed after it accepted incorrect answers and blocked usable ones.
The [decision and experiment notes](tmp/answer-verification-workflow.md) retain
the evidence and limitations. Offline evaluation still measures returned answers.

Evaluations use DeepEval with a versioned GAIA-compatible deterministic scorer
and optional G-Eval semantic review (`--judge-model`). Reports record separate
runtime and grading errors, policy versions, scores, reasons, and traces.
`python -m evals.regrade PATH_TO_SAVED_RUN` creates a new offline regrade without
overwriting historical outputs or making model requests. Historical baselines
above used earlier scoring policies.

See [the evaluation guide](evals/README.md) for setup and options. To run Gemma
on the first ten Level 1 questions without attachments:

```powershell
uv run --env-file .env python -m evals --model google/gemma-4-31B-it --top-n 10 --exclude-attachments
```

## Experiment with Python in E2B

Set `E2B_API_KEY` in `.env` and start a REPL with `uv run --env-file .env python`.
Try these calls individually.

```python
from agent_harness.tools import PythonTool

runner: PythonTool = PythonTool()
print(runner.execute("squares = [i**2 for i in range(5)]\nprint(squares)\nsum(squares)"))
print(runner.execute("sum(squares)"))  # NameError in a fresh sandbox
```

Add `run_python` to the eval CLI's `--tools` list to let the model use it.
Each call sends the snippet to E2B and may incur charges. Keep secrets out of
snippets. Standalone calls and regular evaluations default to offline sandboxes.
Project files are not mounted.
Standalone calls have a 20-second timeout and the sandbox expires after 60 seconds
if cleanup fails. Long text observations retain the first and last 4,000
characters. Images and generated files are not returned.

### Ask the agent a question

From the project root, run a single question with `run_python` and `run_shell` enabled.
Omit the question to enter it interactively.

The playground enables outbound internet access so generated Python can
download public datasets directly. Keep sensitive data out of prompts and code.
The playground starts one E2B sandbox on the first tool call. Variables,
imports, functions and temporary files persist across calls for that question.
Use `/home/user` to exchange files between Python and Bash. Each Bash call
starts a new process, so shell variables and working directory changes do
not persist. Shell output includes the exit status, stdout and stderr.
Each call has a 20-second timeout. The sandbox closes when the run ends and
has a five-minute lifetime limit. A new question starts fresh. To replay
saved snippets, run them in order with Bash and a persistent Python kernel
in the same sandbox. Standalone
`PythonTool()` and regular evaluations still use a fresh sandbox per call.

```powershell
uv run --env-file .env python -X utf8 -m evals.play "Create a list of squares from 1 through 10. In a second call, sum the saved list."
```

Edit [the default system prompt](evals/play/python_prompt.txt) or pass
`--system-prompt .\my-prompt.txt` to use another UTF-8 file. The agent
appends its usual turn budget and verification instructions. After the run,
the terminal shows each Python call, its output, and the answer.

The runner uses `MODEL_NAME` if set. Otherwise it uses `google/gemma-4-31B-it`
with `HF_TOKEN`, or `gpt-5-mini` with `OPENAI_API_KEY` for
`MODEL_PROVIDER=openai`. Model and sandbox usage may incur charges.

Each completed playground run prints the path to an offline viewer under
`.runs/play/<run_id>/trace.html`. Open it to inspect the system prompt,
expanded Python and Bash calls, outputs and final answer. The same directory contains
`trace.json` and the exact snippets in `code/step_01.sh`, `code/step_02.py`,
and so on. Runs without tool calls leave the code folder empty. Traces
include your question and tool data in plain text. Review before sharing.

To open the latest trace in PowerShell, run

```powershell
Get-ChildItem .runs/play -Recurse -Filter trace.html |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1 |
    Invoke-Item
```

### Tracking redundant tool calls

New GAIA and playground reports include `tool_redundancy` per question and
for the run. The viewer shows potential repeats and one-based event numbers.
To inspect an older run without changing it or calling a model, use
`uv run python -m evals.redundancy PATH_TO_RUN_DIRECTORY`.

The rate divides flagged calls by all tool calls in recorded traces.
Missing traces are excluded and a zero denominator yields a null rate.
Within a question, a flag requires the same tool, matching arguments and
identical successful output. Python and math use syntax trees to ignore
formatting and redundant parentheses. Tool errors, nonzero Bash exits and
recognizable Python exceptions do not qualify. Review flags for intentional
verification or side effects. Different snippets that repeat a download
can escape detection. Flags do not affect grading.
### B03 with Tavily and stateful Python

Run the same non-visual cohort with two tools using

```powershell
uv run --env-file .env python -X utf8 -m evals --b03 --model google/gemma-4-31B-it --output-dir .runs/b03
```

Use the model and dataset credentials from the standard evaluation plus
`TAVILY_API_KEY` and `E2B_API_KEY`. This run uses paid services. B03 selects
`web_search` and `run_python` automatically. Each question gets a separate
internet-enabled E2B environment when needed. The harness copies the current
attachment into `/home/user`, checks the uploaded bytes, and supplies only
the sandbox path to the agent. The environment closes after that question.
The controlled web filter covers Tavily results. Direct Python network
requests bypass that filter, so review traces before counting accepted answers.

### B04 with code-first instructions

Run `uv run --env-file .env python -X utf8 -m evals --b04 --output-dir .runs/b04`
to use B03's two tools and sandbox settings with the editable `B04_PREFIX` in
[evals/prompts.py](evals/prompts.py). The prefix comes before the original GAIA
instructions. The agent appends its normal turn budget and verification policy.
The report records the combined instructions in `metadata.instructions`.
Use `--b03` for the same setup without the prefix.
