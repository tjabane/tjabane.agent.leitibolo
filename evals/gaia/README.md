# GAIA evaluations

This directory is a scaffold, not a working benchmark runner.

## Components

- `dataset.py`: load the selected dataset split, task IDs, questions, and attachments.
- `schemas.py`: define separate agent inputs, private reference answers, predictions, and scores.
- `runner.py`: create an isolated workspace per task and invoke the harness.
- `scorer.py`: implement and verify scoring against the benchmark's official rules.
- `report.py`: aggregate task success and resource usage.
- `configs/smoke.yaml`: fixed task IDs for development.
- `configs/full.yaml`: broader evaluation configuration.
- `fixtures/`: small synthetic inputs for testing evaluation code.

## Data boundaries

Store downloaded data and attachments in `data/gaia/`.
Follow the dataset's access and licensing requirements when adding a download adapter.
Only questions and attachments may enter the agent's context or task workspace.
Keep reference answers in the evaluation process and pass them to the scorer after execution.
Do not expose answer-bearing dataset files through agent tools.

Use separate development and held-out evaluation tasks. Record task selection and configuration
for each run. Do not interpret an empty task selection as a successful evaluation.

## Run artifacts

Write each run to `.runs/gaia/<run-id>/`, including:

- Resolved configuration, model identifier, and code revision.
- Predictions keyed by task ID, with status and final answer.
- Model and tool traces, with errors and stopping reasons.
- Per-task scores, duration, token usage, and cost when available.
- Aggregate reports, including attempted tasks, failures, and accuracy by difficulty.

Keep real dataset files and run artifacts out of Git.
