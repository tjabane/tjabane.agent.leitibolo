# Development evaluations

Small, editable checks for the agent during development. These are separate from
GAIA benchmark evaluations.

The default `marathon.yaml` selects GAIA Level 1 validation task
`e1fc63a2-da7a-432f-be78-7c4a95598703`: the Eliud Kipchoge Earth-to-Moon marathon
pace question. Its question and reference answer are loaded from
`gaia-benchmark/GAIA`, configuration `2023_level1`, split `validation`.
Your Hugging Face account must have access to the dataset; the first run downloads
and caches it. Even dry-run resolves the selected task, but does not call the model.

Reference answers are used only by the scorer and are not included in model
requests. Scoring compares the answer with surrounding whitespace removed.
The marathon eval supplies `web_search` and `math` tools, with up to 10 model turns.
The model receives a remaining-turn count. The last turn disables tools and asks
for a final answer using the evidence already gathered.
Export `TAVILY_API_KEY` for search. The `tools` list in each config selects tools;
omit it to run without tools.

`basic.yaml` retains the original "What is 2 + 2?" smoke check.

From the repository root, validate the configuration without making an API call:

```powershell
uv run agent-harness eval --dry-run
```

The marathon eval uses `google/gemma-4-31B-it`. It reads your existing
`HF_TOKEN` environment variable. Run it with:

```powershell
uv run agent-harness eval
```

Set `MODEL_NAME` to override the model from the YAML config. The default provider
is `auto`; set `MODEL_PROVIDER` to choose one explicitly.
Settings are read from shell environment variables; `.env` is not loaded
automatically. An existing Hugging Face login can supply the token when `HF_TOKEN`
is absent.

If the Tavily key is stored in `.env`, load it explicitly for the command:

```powershell
uv run --env-file .env agent-harness eval
```

You can also use `python -m agent_harness eval` from the activated environment.
To select another configuration or report directory:

```powershell
uv run agent-harness eval --config evals/dev/basic.yaml --output-dir .runs/dev
```

Each run writes `.runs/dev/<run-id>/result.json` with its configuration, model,
score, answer or error, duration, and conversation events. Capturing partial
output and token usage remains pending, covered by two failing regression tests.
API credentials are not stored in the report. Exit codes are `0` for a pass,
`1` for a wrong answer or agent error,
and `2` for configuration errors.
