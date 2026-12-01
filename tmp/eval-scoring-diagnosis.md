# Evaluation scoring diagnosis — 2026-12-01

Status: the normalization and extraction defects below have been addressed by
`gaia-compatible-v1` and `final-answer-line-v2` in `evals/scoring.py`. The original
findings below describe the old policy. New reports record policy versions;
`python -m evals.regrade PATH` creates separate offline regrades. Runtime and
grading failures are now separate report categories. See
[the grading guide](../evals/README.md#deepeval-grading) for current behavior.

Reference interpretation still needs manual review: the Doctor Who answer
matches the complete first heading while the reference contains only the
location. In the later parallel run, the paper answer is a 2000 presentation on
the author's publication list, while the reference is a 2001 refereed paper.
Neither normalization nor a generic semantic judge should silently resolve
these differences by changing the benchmark reference.

The headline score mixes answer matching with runtime failures. The scorer also
differs from GAIA's published scorer. These are separate problems; this audit
does not rerun the models, change scoring rules, or rewrite historical reports.

## Reproduction

Run from the repository root:

```powershell
uv run python -X utf8 tmp/diagnose-eval-scoring.py
```

The script loads the saved GPT-5-mini/GPT-5 four-task report and compares its
returned answers with a pinned, checksum-verified copy of the
[official GAIA scorer](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/9f133d71362e77b3539f1514f31b9c101a545fec/scorer.py).
The first execution downloads that public source if absent. It makes no model or
judge requests. Output: `.runs/score-audit/diagnosis.json`.

Input report:
`.runs/evals/20261201T164037742034Z-76862e6c484749bcafa1a0a65ff0cc6a/results.json`.
The diagnosis requires this local historical run and its traces.

## Findings on the four tasks

| Task | Returned answer / state | Current result | Official scorer on returned answer | Diagnosis |
| --- | --- | --- | --- | --- |
| Moon marathon | `17000`; reference `17` | Wrong | Wrong | Actual requested-unit error, not a scorer defect |
| Ping-pong | Runtime verification error; last candidate `3` | Error, unscored | No returned answer to score | Removed verifier blocked a candidate that passes both scorers |
| Paper title | `Mapping human-oriented information to software agents for online systems usage` | Wrong | Correct | Our normalization incorrectly penalizes the hyphen relative to GAIA |
| Doctor Who | `INT. THE CASTLE - DAY`; reference `THE CASTLE` | Wrong | Wrong | Extra answer scope, not repaired by official normalization |

Rescoring the three returned answers gives **1 correct, 2 wrong, 1 runtime error
across 4 tasks**, rather than the saved 0 correct, 3 wrong, 1 error. This is an
offline scoring comparison of the same outputs, not a new agent score. Counting
the unreturned ping-pong candidate would be a different counterfactual measure,
not a legitimate replacement for the recorded runtime error.

## Normalization mismatches

Our `score_answer` removes all whitespace and applies `casefold()` to every
answer. The official scorer chooses numeric, ordered-list, or text comparison
based on the reference. For ordinary text it removes ASCII punctuation; numeric
answers are parsed as floats after removing currency/percent signs and grouping
commas. Lists accept comma/semicolon separators, compare numbers numerically,
and retain punctuation in text elements.

The executable probes demonstrate false negatives for `17.0` versus `17`,
`$1,000` versus `1000`, `1.0,2.00` versus `1,2`, and hyphenated ordinary text.
Our matcher also produces a false positive for `1 7` versus `17` because it
deletes the internal space before numeric validation. Simply stripping all
punctuation would damage negative/decimal numbers and list text; normalization
must be sensitive to the reference type.

## Extraction risks, not observed explanations for these four results

`extract_final_answer` uses an unanchored marker search and `\s*`, then picks the
last match. Diagnostic probes show that it can consume the next line after an
empty answer marker and can replace a real answer with a later prose mention of
`FINAL ANSWER:`. Inline code backticks are preserved. These are reproducible
parser weaknesses, but none explains this run's paper-title mismatch.

## Reporting and interpretation

- `EvalResult.correct` and the CLI exit status use only `Answer Match`; optional
  semantic judgments are separate. A semantic pass never changes the headline.
- A runtime rejection is never graded. The evaluator retains it as an error;
  the lost ping-pong pass came from the now-removed verifier, not DeepEval.
- DeepEval executes our custom metric. The numeric/list/punctuation policy is
  implemented by our code, not supplied by DeepEval itself.
- The optional semantic rubric intentionally accepts equivalent quantities from
  the full response, separately from output-format compliance. It can therefore
  disagree with the requested-unit/benchmark result; it should not be presented
  as the official score.
- This selected four-task set, changing models/budgets, cached web results, and
  unpinned dataset revision do not establish a full GAIA benchmark accuracy.

## Recommended changes after this diagnosis

1. Use a versioned GAIA-compatible deterministic metric for GAIA runs. Cover
   numeric, list, text, sign, decimal, punctuation, and malformed-number cases.
2. Keep semantic review optional and separately labeled. Do not silently relax
   unit requirements or accept substrings to turn Moon/Doctor Who into passes.
3. Harden answer extraction with explicit line/marker rules and regression cases.
4. Report correct, wrong, runtime-error, and unscored counts together. Compare
   score-policy revisions only through separately saved regrades of fixed outputs.
