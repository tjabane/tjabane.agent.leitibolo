# Agent harness

A Python project scaffold for a reusable agent harness and GAIA evaluations.
The agent runtime, tools, dataset adapter, and evaluation pipeline are placeholders.

## Setup

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m agent_harness --help
```

The installed CLI is also available as `agent-harness`.

## Layout

- `src/agent_harness/agent/`: agent loop, execution state, and stopping policy.
- `src/agent_harness/models/`: model client and normalized message types.
- `src/agent_harness/tools/`: tool definitions, registry, and controlled execution.
- `src/agent_harness/sessions/`: persistence and lifecycle events.
- `src/agent_harness/prompts/`: packaged agent instructions.
- `evals/gaia/`: dataset loading, evaluation execution, scoring, and reporting.
- `tests/`: unit and integration tests.
- `data/gaia/`: local dataset and attachments; ignored by Git.
- `.runs/gaia/`: local predictions, traces, scores, and reports; ignored by Git.

See [the GAIA evaluation guide](evals/gaia/README.md) for implementation boundaries.
