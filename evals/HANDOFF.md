# Session handoff | 23 December 2026

**Resume with an offline review of B01, including all 27 correct answers.**
Both live baselines are complete. Bandwidth is limited and the saved traces
are sufficient for the review. No new run is needed to resume.

## Decision and results

Use B01 as the standard for future experiments. The CLI now selects 42
non-visual GAIA Level 1 validation questions with controlled filtering by
default. The saved control used `google/gemma-4-31B-it` via Hugging Face auto,
math, Tavily, web browsing, file reading, one worker, ten turns and 2,048
output tokens. Explicit model or environment settings can override the default.
Keep the control fixed while testing one intervention at a time.

| Arm | Correct | Wrong | Runtime errors | Flagged sources |
| --- | ---: | ---: | ---: | --- |
| B00 unrestricted | 27 | 13 | 2 | 25 visible |
| B01 controlled | 27 | 10 | 5 | 24 blocked |

Both scored 64.3%. They shared 24 correct answers. The rules found no
remaining matches on replay of B01. Undetected contamination is still possible.
Neither 42-task run has a manual acceptance score yet. Earlier 20-question
reviews in `capabilities/` cover a different cohort.

## Next session

1. Open the saved B01 trace viewer and the local worksheet below. Review every
   attempt using the [rubric](capabilities/README.md). Include positive evidence,
   failed actions and recovery. A correct answer with an observed violation
   fails behaviour. Missing evidence stays unresolved. Use one-based event
   numbers including the user message. Record integrity separately from behaviour.
2. Check Q3 and Q37 for output limits and Q32, Q39 and Q52 for turn exhaustion.
   These are original dataset numbers. Join by task ID using the
   [cohort tags](capabilities/level_1.csv), since the filtered order skips tasks.
3. Generate the report and record accepted successes out of 42 in the
   [research notebook](HYPOTHESES.md). Targets are 30 accepted and 34 correct.
   Review B00 separately to compare reliance across arms.
4. Before changing the prompt, define H01's success criterion. Compare against
   B01 on instruction failures, accepted answers, regressions and cost. See
   [base prompt](prompts.py) and [turn policy](../src/agent_harness/agent/policy.py).
   Planning, CodeAct, reflection and verification experiments are still pending.

## Local artifacts

Run these offline commands from the project root on the original machine.
Git ignores `.runs/`, including raw source audits and the worksheet. Keep the
original results intact. The paired summary is in `.runs/paired-comparison.json`.

```powershell
$b = ".runs/B01/20261223T100049169499Z-54702762fead478a81e7b4582f545b7f"
$a = ".runs/B00/20261223T095535946308Z-39047d6adf1a4f7b8a35cc5871187c77"
$sheet = ".runs/B01/review.csv"
if (!(Test-Path $sheet)) {
    .venv/Scripts/python -X utf8 -m evals.behaviour $b --template $sheet
}
# Inspect $b/trace.html or $b/traces.json and complete the worksheet.
.venv/Scripts/python -X utf8 -m evals.behaviour $b --reviews $sheet
.venv/Scripts/python -X utf8 -m evals.compare_web $a $b
```

The [evaluation guide](README.md) covers audit logs, comparison with review
worksheets and explicit B00 reproduction. The two known unit suite failures
concern output-limit token usage and partial response retention. They were
reproduced on the earlier unchanged revision. The unrelated untracked
`tmp/retry-missing-eval-attachments.py` predates this work.
