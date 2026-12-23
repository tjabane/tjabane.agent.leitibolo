# Session handoff | 23 December 2026

**Resume with an offline review of B00, including all 27 correct answers.**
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
remaining matches on replay of B01. Manual review found task material missed by the rules on five tasks.
B01 accepted 12/42. See the [report](capabilities/b01.md),
[worksheet](capabilities/b01.csv) and [notebook](HYPOTHESES.md).

## Next session

1. Review B00 separately using the [rubric](capabilities/README.md).
   Join by task ID and use one-based events including the user message.
   Keep integrity separate from behaviour. Inspect all 42 attempts.
2. Generate the B00 report and compare reliance, accepted answers and
   regressions across arms. Check for Who_and_When material in both.
3. Compare acceptance using the frozen [risk register](capabilities/contamination_v1.csv).
   The offline reporter includes both groups. B01 accepted 9/26 clean and
   3/16 at risk. Keep the system prompt and B01 fixed. H01 is retired.

## Local artifacts

Run these offline commands from the project root on the original machine.
Git ignores `.runs/`, including raw source audits and the worksheet. Keep the
original results intact. The paired summary is in `.runs/paired-comparison.json`.

```powershell
$b = ".runs/B01/20261223T100049169499Z-54702762fead478a81e7b4582f545b7f"
$a = ".runs/B00/20261223T095535946308Z-39047d6adf1a4f7b8a35cc5871187c77"
$sheet = ".runs/B00/review.csv"
if (!(Test-Path $sheet)) {
    .venv/Scripts/python -X utf8 -m evals.behaviour $a --template $sheet
}
# Inspect $a/trace.html or $a/traces.json and complete the worksheet.
.venv/Scripts/python -X utf8 -m evals.behaviour $a --reviews $sheet
.venv/Scripts/python -X utf8 -m evals.compare_web $a $b
```

The [evaluation guide](README.md) covers audit logs, comparison with review
worksheets and explicit B00 reproduction. The two known unit suite failures
concern output-limit token usage and partial response retention. They were
reproduced on the earlier unchanged revision. The unrelated untracked
`tmp/retry-missing-eval-attachments.py` predates this work.
