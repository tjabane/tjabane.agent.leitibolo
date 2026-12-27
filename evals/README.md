# Evaluation design

Recorded benchmark runs are listed in the [evaluation log](RESULTS.md).

See the [Level 1 capability tags and behaviour review guide](capabilities/README.md)
for reviewing both successful and unsuccessful runs.

Proposed structure: dataset → agent execution → scoring → report.
The evaluation runner executes our agent, then uses DeepEval to grade its outputs.

## Visual spreadsheet capabilities evaluation (Q10 & Q28)

Run the 2 Level 1 visual spreadsheet tasks (`Q10` and `Q28` — cell fill-color
grid puzzles excluded from the 42-task non-visual cohort) with `--spreadsheets`:

```powershell
# Q10 and Q28 using the B06 configuration (run_python + web_search, high reasoning, 15 turns)
uv run --env-file .env python -X utf8 -m evals --spreadsheets --b04 --model google/gemma-4-31B-it --reasoning-effort high --max-tokens 8192 --max-iterations 15 --concurrency 2 --output-dir .runs/spreadsheets
```

Local cached `.xlsx` paths are resolved automatically and uploaded to the E2B
sandbox when using `--b03`, `--b04`, or `--b09`.

## B09 Python bridge

Run the non-visual Level 1 comparison with B06 from the repository root.

```powershell
uv run --env-file .env python -X utf8 -m evals --b09 --model google/gemma-4-31B-it --reasoning-effort high --max-tokens 8192 --max-iterations 15 --concurrency 5 --output-dir .runs/b09
```

The model sees only `run_python`. Inside the question's persistent E2B
session, `web_search(query, max_results=5)` returns a dictionary with a
`results` list of titles, URLs and content. `web_browse(url)` returns a
dictionary with `title`, `source_url` and readable HTML `text`. Print the
evidence needed for the next turn. A failed host call raises `RuntimeError`.

The host reads framed requests from streamed stdout, runs the cached and
audited tools and writes JSON replies to per-request files in the sandbox.
Only the host needs provider credentials. Each cell has 60 seconds including
web calls. Each helper waits up to 40 seconds for a reply. As in B06,
direct sandbox internet traffic bypasses the host cache and audit.

In `traces.json`, nested calls and results carry the outer `parent_call_id`.
They count toward tool usage and repeat detection. Filter for calls without
a parent to measure model-facing calls. The model receives the outer Python
observation only. Attachments use the standard verified sandbox upload.

## Paired web baselines

Track hypotheses and decisions in the [research notebook](HYPOTHESES.md).
Both commands use live inference and may spend search credits. Run sequentially
from the repository root. Use the same revision, environment and cache.

```powershell
$common = @("--model", "google/gemma-4-31B-it", "--non-visual", "--concurrency", "1")
uv run --env-file .env python -X utf8 -m evals @common --web-mode unrestricted --output-dir .runs/B00
uv run --env-file .env python -X utf8 -m evals @common --web-mode controlled --output-dir .runs/B01
```

Both arms inspect each Tavily or Exa result and each downloaded page after
retrieval, including cache hits. The opt-in unrestricted arm records matches
without changing model inputs. Controlled runs drop matched results and replace
a blocked page with an empty observation. The rules look for benchmark references,
task IDs, answer records, mock solution code and published agent traces.
They are heuristic and can miss paraphrases or block relevant material.
They do not prevent outbound requests, filter local files or detect memorisation.

The checkpoint folder holds `web-audit.jsonl` with matched raw sources, rule
names, task IDs and blocking decisions. Keep it private with the run. The final
results metadata includes its path and `web_audit` counters. Hits and misses
count lookups, including misses followed by request failures. Blocked or exposed
counts are source occurrences, including duplicates. Never infer reliance from
these counts alone. The agent does not receive the audit or rule names.

Set `$a` and `$b` to the final run directories printed by the commands.
The following commands are offline. Use a new output path for each replay.

```powershell
python -m evals.observations $a --audit .runs/replay-B00.jsonl
python -m evals.compare_web $a $b
python -m evals.behaviour $a --template .runs/B00.csv
python -m evals.behaviour $b --template .runs/B01.csv
# Complete both worksheets before passing them to the comparison.
python -m evals.compare_web $a $b --reviews .runs/B00.csv .runs/B01.csv
```

Replay applies current controlled rules to saved tool outputs. It cannot
reconstruct removed sources or predict changed answers. Follow the
[review guide](capabilities/README.md) and record integrity as `clean`,
`exposed`, `suspected`, `confirmed` or `unknown`, optionally followed by
`:event numbers:reason`. A blank field means unreviewed. Classify only what
the model saw. The comparison reports fractions over all attempts, sums task
seconds and lists paired score transitions. Token usage is unavailable in
the current trace format.

## Running from the command line

To use Exa instead of Tavily, set `EXA_API_KEY` in your shell or `.env` and select
`exa_search` in `--tools`:

```powershell
uv run --env-file .env python -X utf8 -m evals --model google/gemma-4-31B-it --level 1 --top-n 10 --tools math exa_search web_browse file_reader
```

Exa uses automatic search with source highlights, returning the same query,
title, URL, and content JSON fields as the Tavily tool. Missing titles or
highlights become empty strings. Successful responses use the shared 30-day
SQLite cache with provider-specific keys. HTTP errors include the status code
without exposing the provider response body. The default tools are unchanged.

To let the agent open web search results, include `web_browse` in `--tools`:

```powershell
uv run --env-file .env python -m evals --tools math web_search web_browse
```

`WebBrowseTool` in `agent_harness.tools.web.browsing` accepts exactly one `url`
argument and returns JSON with `title`, `source_url` (after redirects), and
`text`. It uses Requests and Beautiful Soup without an API key. Only HTTP(S) HTML
pages are supported; JavaScript is not executed. Scripts, styles, templates,
and head metadata are removed, but navigation text may remain. Defaults are a
30-second HTTP timeout, at most five redirects, and a 2 MB decompressed download
limit. Missing titles return an empty string; unsupported content, empty pages,
invalid URLs, and request failures produce tool errors. B01 includes browsing.

From the repository root, set `MODEL_NAME` to a hosted Hugging Face chat model
with tool support, and configure `HF_TOKEN` and `TAVILY_API_KEY` in your shell.
An existing Hugging Face login can also supply the token.

```powershell
uv run python -m evals --level 1 --top-n 5
```

To load settings from your existing `.env` file:

```powershell
uv run --env-file .env python -X utf8 -m evals --level 1 --top-n 5
```

The CLI defaults to B01. It runs the 42 non-visual Level 1 tasks with controlled
filtering, ten turns, 2,048 output tokens, one worker, math, Tavily, browsing
and file reading. With no configured model it uses `google/gemma-4-31B-it`.
The examples above limit that run to five questions. Use `--all-modalities`
to restore the mixed selection. That selection, other levels and
`--exclude-attachments` default to five questions with math and search.
Use `--top-n 53` with `--all-modalities` for the full Level 1 validation set.
Use `--model` to override
`MODEL_NAME`, `--max-iterations` and `--max-tokens` to change limits, or
`--tools math` to run with only the calculator. `--tools` with no names disables
tools. Web search requires `TAVILY_API_KEY`.

Evaluation agents cache successful searches and extracted pages for 30 days in
`.runs/cache/web_search.sqlite3`. Repeated searches reuse the saved response
across runs instead of spending Tavily credits. New or expired searches still
make live requests and require `TAVILY_API_KEY`; cache hits do not require a key.
Existing entries retain their original expiry. Old traces are not imported.
Page keys include the validated URL, extraction version and download limit.
The cached value is the unfiltered tool JSON, before any source removal.

The key includes the provider and every search option, including `max_results`.
Query normalization trims surrounding whitespace only; capitalization and
punctuation remain significant. Failed or malformed provider responses are not
cached. Returned source JSON has the same format for cached and live results.

For programmatic runs, pass `web_search_cache_path=PATH` to `create_agent()` to
select a database, or `web_search_cache_path=None` to disable caching. For tools
constructed directly, inject `WebSearchCache(path, ttl_seconds=86400)` using
`WebSearchTool(cache=cache)`; a plain `WebSearchTool()` remains uncached. The cache
uses SQLite from the Python standard library and `.runs/` is ignored by Git.
Cache-only and explicit refresh modes, per-call cache metadata in traces, and
fixed cache snapshots remain follow-up work. Policy comparisons should account
for the difference between live retrieval and reused search evidence.

For the first ten Level 1 questions without attached files, use:

```powershell
uv run --env-file .env python -X utf8 -m evals --model google/gemma-4-31B-it --level 1 --top-n 10 --exclude-attachments
```

The attachment filter runs before the question limit, preserving dataset order.
Links to external resources (such as YouTube) are not considered attachments.

Agent construction lives in `evals.agent_factory`. The factory creates
the model client and tools, supplies the instructions and limits, and closes the
client when evaluation finishes:

```python
from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.evaluator import evaluate
from evals.gaia import load_tasks


async def run_evaluation():
    tasks = load_tasks(level=1, top_n=5)
    async with create_agent(ModelSettings.from_env()) as agent:
        return await evaluate(tasks, agent)
```

The factory also accepts custom `instructions`, `tool_names`, `max_iterations`,
and `max_tokens`.

Office attachments can be read by enabling `file_reader` in `tool_names` (or
`--tools`). The tool returns Word paragraphs and tables in document order, and
Excel sheet values plus explicit cell fill colors with coordinates. Excel formula
results come from cached workbook values; formulas are not recalculated. Theme
and indexed colors retain their identifiers rather than being resolved to RGB.

The evaluator passes the question and local attachment path to the agent, leaving
the reference answer and annotator metadata out of the prompt. GAIA's attachment
paths are repository-relative, so download the file first, for example with
`huggingface_hub.hf_hub_download`, and set the task's `file_path` to the returned
local path using `dataclasses.replace`. Automatic attachment downloads are not
implemented. The default tool selection remains `math` and `web_search`.

The default instructions are GAIA's recommended system prompt, stored in
`evals/prompts.py`. It requests the `FINAL ANSWER:` template and specifies number,
text, and list formatting. The agent may include reasoning before the final line.

Completed runs also include `trace.html`, an offline trace explorer with task
search, outcome filters, answer comparison, and expandable chronological events.
Tool calls are paired with results by call ID, with readable source excerpts and
raw JSON available. Event times are relative to the first recorded event; the
viewer does not infer unrecorded model reasoning or request durations. Execution
checkpoints retain JSON only. To create HTML for an existing saved run:

```powershell
uv run python -m evals.view .runs/evals/RUN_ID
```

The command prints each task's answer, reference, outcome, and duration, followed
by totals. Each completed run also saves `results.json` and `traces.json` in a
unique directory under `.runs/evals/`; the CLI prints that path. Change the parent
directory with `--output-dir PATH`. Runs with incorrect answers or recorded
errors are saved too. Results include task data, scores, durations, raw final
responses, errors, and run settings. Traces contain ordered conversation events,
including tool arguments and outcomes, event IDs, run IDs, and timestamps.
Unavailable contexts are stored as null. Unrecorded model-internal reasoning is
not included. Completed task executions are checkpointed before grading under
`checkpoints-<id>/` in the output directory, with each task's result and trace in
a unique child directory. Their metadata contains the original `task_index` and
`stage="agent_execution"`; successful executions are still unscored at that point.
An interruption retains these completed checkpoints. In-flight tasks and partial
grading are not saved, and automatic resume is not implemented. The final combined
report is written only after grading completes.

For programmatic use, call `evals.report.save_results(results, output_dir,
metadata={"model": "your/model"})`; it returns the new run directory. Supply only
nonsecret settings in metadata. `.runs/` is ignored by Git.

## Agent completion

Agents return completed model responses directly for answer extraction and
offline grading. The experimental separate LLM verifier was removed because it
accepted incorrect answers, rejected usable answers, and added model requests
and runtime errors without a demonstrated accuracy benefit in the selected runs.
See the [decision and experiment notes](../tmp/answer-verification-workflow.md).
Historical results and verification traces remain saved in their run directories.

To use an OpenAI answering agent, set `MODEL_PROVIDER=openai` and
`OPENAI_API_KEY`, then run:

```powershell
uv run --env-file .env python -X utf8 -m evals --model gpt-5-mini --max-tokens 8192 --top-n 1 --exclude-attachments
```

The model's completion budget includes reasoning tokens. Hugging Face providers
use `HF_TOKEN`; `MODEL_PROVIDER` defaults to `auto` for Hugging Face inference.

### Reasoning effort

Set `MODEL_REASONING_EFFORT=high` or pass `--reasoning-effort high` to
request higher effort from the answering model. The CLI overrides the
environment. Leaving both unset omits the parameter and preserves provider
defaults. The value `none` explicitly requests reasoning be disabled.

The CLI accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`. Supported values vary by model and provider. Both clients send
`reasoning_effort` through Chat Completions. A rejected setting surfaces
as an error without a fallback. The prompt, turn limit, judge and
`--max-tokens` remain unchanged. Higher effort can leave fewer tokens for
the final answer when the completion budget includes reasoning.

Checkpoints and final reports store the requested `metadata.reasoning_effort`
or `null` for the provider default. This records the request only. Verify
model support before interpreting a run, especially for routed HF models.
The web comparison requires matching effort settings across both arms.

Final `metadata.token_usage` aggregates returned answering-model completions
across workers, including output-limit responses. A metric is `null` if
any response omits it or no completions were returned. Reasoning tokens
may already be included in output tokens. Exclude judge calls and failed
requests without a response when reconciling these totals.

## DeepEval grading

DeepEval runs our local `Answer Match` metric, backed by the versioned policy in
`evals/scoring.py`. It requires no judge API key. `gaia-compatible-v1` follows the
[official GAIA scorer](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/9f133d71362e77b3539f1514f31b9c101a545fec/scorer.py)
at the pinned revision, selecting comparison rules from the reference type:

- Numbers are compared as floats. Predictions may contain dollar/percent signs
  and grouping commas. `17.0` matches `17`; `1 7` and `17000` do not match `17`.
- Ordered lists accept comma/semicolon separators, compare numeric elements
  numerically, and preserve punctuation in text elements.
- Ordinary text ignores whitespace, ASCII punctuation, and letter case. The
  paper title's hyphen is therefore insignificant.

Empty answers and non-finite numbers are rejected. The latter deliberately avoids
the upstream invalid-number-to-infinity sentinel edge case. No unit conversion,
substring matching, or floating-point tolerance is added. References remain
unchanged, including cases that warrant manual review.

Every saved report records the scorer version, upstream revision, and extraction
version under `metadata.grading`. Older reports remain historical measurements
under their recorded policies; use separate regrades for comparisons.

Add `--judge-model YOUR_JUDGE_MODEL` to also run DeepEval's `GEval` semantic
correctness metric. Configure the credentials required by that DeepEval judge
provider (for example `OPENAI_API_KEY` for an OpenAI judge). Judge calls incur
separate inference costs. The judge sees the question, complete final response,
and reference; references are never passed to the agent itself.

The semantic rubric accepts capitalization/formatting differences and equivalent
quantities when the units are clear in context. It does not apply a blanket
factor-of-1000 rule. Semantic scores are separate from `Answer Match`: headline
accuracy and the CLI exit code use the deterministic metric. Judge errors are
saved in the metric details without discarding the answer or baseline score.
Each saved result includes DeepEval metric scores, thresholds, success flags,
reasons, errors, and judge/cost details when available.

Successful runs with references become DeepEval `LLMTestCase`s, including their
recorded tool arguments and outcomes. Agent failures and tasks without references
are saved but skipped for grading. Our `traces.json` continues to contain the
complete available event history. DeepEval also maintains its own local run
artifacts under `.deepeval/`, which is ignored by Git. Use Python's `-X utf8`
option on Windows because DeepEval's terminal output contains Unicode characters.

Exit codes are 0 when every selected task
passes, 1 for incorrect answers, errors, or unscored tasks, and 2 for invalid
configuration. `python -m evals --help` lists the options.

## Offline regrading

Regrade existing responses without running agents or model judges:

```powershell
uv run python -X utf8 -m evals.regrade .runs/evals/RUN_ID
```

Multiple source paths are accepted. New reports and preserved traces are saved
under `.runs/regrades/` (override with `--output-dir`). The source files are never
overwritten. Regrades record the original file hash, run ID, summary, and grading
policy, and retain each row's former judgment under `source_grading`.

Only successful raw responses with public references are re-extracted and scored.
Runtime failures remain failures even if their traces contain correct candidates.
Missing raw responses become grading errors; missing references remain unscored.
Previous semantic scores are preserved as historical data, not reused as fresh
judgments. New regrade metrics are deterministic only.

## Reading GAIA tasks

Run from the repository root:

```python
from evals.gaia import load_tasks

tasks = load_tasks(level=1, top_n=5)
task = tasks[0]
print(task.task_id, task.level, task.question)
```

`GaiaTask` represents a complete dataset row with Python field names. It retains
the reference answer, attachment name and path, and annotator metadata.
`load_tasks()` accepts levels 1, 2, or 3 and defaults to the validation split;
`split="test"` loads test tasks, whose reference answers may be unavailable.
`top_n=5` returns the first five questions in dataset order (or fewer if the
split is smaller). Omit `top_n` to load all questions; `top_n=0` returns an empty list.
Use `load_tasks(level=1, top_n=10, include_attachments=False)` to select the first
ten questions without attachments. By default, attachment tasks are included.
Dataset access requires an authorized Hugging Face account. Downloads are cached.

```mermaid
flowchart LR
    D[Dataset row] --> C[Evaluation case]
    C -->|Question and attachments| A[Agent]
    A --> R[Answer and execution trace]
    C -->|Reference answer| S[Scorer]
    R --> S
    S --> E[Evaluation result]
    E --> P[Aggregate report]
```

The runner owns the complete case. The agent receives only the question and
attachments; the reference answer and annotator's solution stay with the
evaluator.

## Components

| Component | Responsibility | Example contents |
| --- | --- | --- |
| `GaiaTask` | Represent the original dataset row | Question, level, reference answer, files, annotator metadata |
| `EvalCase` | Represent a task independently of GAIA | ID, input, attachments, expected answer, metadata |
| `AgentResult` | Record what the agent did | Answer, error, conversation, tool calls, usage |
| `Score` | Record a grading decision | Metric, value, explanation |
| `EvalResult` | Associate execution and scores with a case | Case ID, agent result, scores, duration |
| `Experiment` | Describe one run across a dataset | Agent configuration, dataset version, results, totals |

Begin with `GaiaTask` directly. Introduce `EvalCase` when another dataset needs
the same evaluation pipeline.

## Evaluating tasks

Pass the loaded tasks and a configured `Agent` to `evaluate()`:

```python
from evals.evaluator import evaluate
from evals.gaia import load_tasks


async def evaluate_agent(agent):
    tasks = load_tasks(level=1, top_n=5)
    results = await evaluate(tasks, agent)
    for result in results:
        print(result.task.task_id, result.correct, result.error)
    return results
```

Each `EvalResult` holds the original task, extracted answer, agent result (including
the raw response and conversation context), correctness, duration, and any error.
`evaluate_task(task, agent)` runs a
single task. Each agent run starts with a fresh context.

The `final-answer-line-v2` parser uses the last standalone `FINAL ANSWER:` line,
ignoring markers mentioned in prose, block quotes, or embedded code examples.
An empty declaration stays empty instead of consuming the next line. Balanced
Markdown emphasis/code wrappers and a whole response in a single plain-text code
fence are supported. Without a standalone marker, the plain response is used.
The GAIA-compatible comparison policy above scores the extracted field. The
optional semantic judge separately reviews the full response.
`correct` is
`True` or `False` for scored answers and `None` for unscored tasks. Agent failures
retain their error and context when available. Tasks without a public reference
answer run but remain unscored. `error` identifies runtime failures;
`grading_error` identifies failures of the deterministic grading backend, whose
answers and traces remain available. Summaries partition results into `correct`,
`wrong`, `errors` (runtime), `grading_errors`, and `unscored`. A semantic judge's
error stays in its metric details and does not invalidate a deterministic score.
Attachment tasks require the `file_reader` tool and an existing local `file_path`;
missing tools or files produce recorded execution errors. An empty task selection
raises `ValueError`.

These modules can be imported from the repository root; they do not depend on the
old development eval CLI.

## Evaluating a dataset

Use `--concurrency N` to run up to N independent agent tasks at once. It defaults
to 1. Each worker owns an agent and model client; every task starts with a fresh
context and its own configured iteration budget. Workers reuse their clients
between tasks. The final results and traces preserve input order even when tasks
finish out of order. Progress and checkpoints identify the input index and task
ID, including when a task ID is repeated.

```powershell
uv run --env-file .env python -X utf8 -m evals --model gpt-5-mini --max-tokens 8192 --top-n 4 --exclude-attachments --concurrency 4
```

Set `MODEL_PROVIDER=openai` and `OPENAI_API_KEY` for this example. Hugging Face
agents use their usual model/provider settings. Higher worker counts increase
simultaneous provider requests; SDK retries still apply to each request.

Synchronous tools run in threads so web requests do not block other agents.
Calls within a single agent turn remain sequential. The SQLite search cache uses
separate connections per operation and can be shared by workers. Concurrent
identical cache misses can still issue duplicate searches.

Task execution and grading have independent limits. `--grading-concurrency N`
enables DeepEval concurrency when `--judge-model` is supplied. It defaults to 1;
deterministic answer matching remains synchronous because it makes no model
requests. Task scoring rules are unchanged.

Programmatic parallel runs supply an agent factory rather than sharing an agent:

```python
from contextlib import AbstractAsyncContextManager

from agent_harness.agent.agent import Agent
from evals.agent_factory import create_agent
from evals.config import ModelSettings
from evals.evaluator import EvalResult, evaluate
from evals.gaia import GaiaTask


async def run_parallel(tasks: list[GaiaTask]) -> list[EvalResult]:
    settings: ModelSettings = ModelSettings.from_env()

    def worker_agent() -> AbstractAsyncContextManager[Agent]:
        return create_agent(settings, max_tokens=8192)

    return await evaluate(tasks, agent_factory=worker_agent, concurrency=4)
```

The existing `evaluate(tasks, agent)` API remains sequential. Parallel calls
require `agent_factory`, and exactly one of the two must be supplied. An optional
`on_task_complete(index, result)` synchronous callback receives each ungraded
execution result; the CLI uses it to checkpoint and print progress.

Per-task failures are recorded without stopping other tasks. Setup, checkpoint,
or cleanup failures abort the run and cancel other workers. Cancellation closes
worker clients after active tool threads drain. An already executing synchronous
tool cannot be forcibly cancelled, so tool I/O must use finite timeouts.

Keep `GaiaTask` as data, `Agent` as execution, and scoring as a separate function.
This allows different agents to run against the same questions and grading to
change independently of agent execution.

## References

- [Inspect tutorial](https://inspect.aisi.org.uk/tutorial.html): evaluations combine
  a dataset, solver, and scorer.
- [LangSmith evaluation concepts](https://github.com/langchain-ai/docs/blob/main/src/langsmith/evaluation-concepts.mdx):
  experiments capture example outputs, scores, and execution traces.
