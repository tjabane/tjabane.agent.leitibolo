# GAIA evaluation log

## 2026-12-02

Dates and times below use Africa/Johannesburg (SAST, UTC+02:00).
Times identify when the final reports were saved, rather than execution start times.

### Configuration

- Dataset: `gaia-benchmark/GAIA`, 2023 validation split; all questions at each level,
  including attachment tasks, in dataset order.
- Model: `google/gemma-4-31B-it`; provider: `auto`.
- Evaluated code revision: `fa5a541`, executed in an isolated checkout because
  the main workspace was on the original scaffold revision.
- Parallel task workers: 10.
- Maximum iterations per task: 20, except for the separately recorded Level 1 baseline.
- Maximum output tokens per model request: 8192.
- Tools: `math`, `web_search`, `web_browse`, `file_reader`.
- Prompt: default GAIA prompt plus the existing agent policy; the experimental
  browse-focused prompt was reverted. No new planning, reflection, critic, or
  CodeAct mechanisms were added for these runs.
- Scoring: deterministic `gaia-compatible-v1`, extraction `final-answer-line-v2`;
  no semantic judge. Accuracy is correct answers divided by every selected task,
  including runtime failures. No grading errors or unscored tasks were recorded.

### Complete validation runs

| Level | Report saved (SAST) | Questions | Correct | Incorrect | Runtime failures | Accuracy | Execution and grading time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13:34:41 | 53 | 40 | 11 | 2 | 75.5% | 72.73 s |
| 2 | 13:39:28 | 86 | 43 | 43 | 0 | 50.0% | 154.36 s |
| 3 | 13:44:59 | 26 | 9 | 14 | 3 | 34.6% | 149.26 s |

Reported durations come from `metadata.wall_seconds`: they cover evaluation
execution and grading, excluding initial dataset and attachment preparation.

Runtime failures:

- Level 1: Q23 reached the iteration limit; Q37 reached the model output limit.
- Level 2: none. Responses reporting inability to access an attachment were
  scored as incorrect answers, rather than runtime failures.
- Level 3: Q8 reached the model output limit; Q14 and Q26 reached the iteration limit.

Question numbers are one-based within the corresponding level, with attachment
tasks included. Correct scores measure agreement with the dataset references;
they do not establish that the agent used the intended sources or attachment.

### Level 1 iteration-budget comparison

| Maximum iterations | Report saved (SAST) | Correct / total | Incorrect | Runtime failures | Accuracy | Execution and grading time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 13:31:55 | 37 / 53 | 12 | 4 | 69.8% | 158.93 s |
| 20 | 13:34:41 | 40 / 53 | 11 | 2 | 75.5% | 72.73 s |

The observed difference is three additional correct answers, or 5.7 percentage
points. These are single runs with variable model outputs and a shared web-search
cache, not a controlled estimate of the iteration-budget effect. The shorter
second run does not establish that a larger iteration budget reduces runtime.

### Source artifacts

Raw results, traces, and execution checkpoints remain local under the ignored
`.runs/` directory. The links below require those local artifacts; they are not
included in Git.

| Run | Results | Traces |
| --- | --- | --- |
| Level 1, 10 iterations | [results.json](../.runs/evals/20261202T113155085676Z-162cbd6af129497386fc19f34ec0f8a6/results.json) | [traces.json](../.runs/evals/20261202T113155085676Z-162cbd6af129497386fc19f34ec0f8a6/traces.json) |
| Level 1, 20 iterations | [results.json](../.runs/evals/20261202T113441519915Z-1e8602500b1f4a16bec003bc57cf1781/results.json) | [traces.json](../.runs/evals/20261202T113441519915Z-1e8602500b1f4a16bec003bc57cf1781/traces.json) |
| Level 2, 20 iterations | [results.json](../.runs/evals/20261202T113928226169Z-b887faa753ba4f609e68498fe295dd44/results.json) | [traces.json](../.runs/evals/20261202T113928226169Z-b887faa753ba4f609e68498fe295dd44/traces.json) |
| Level 3, 20 iterations | [results.json](../.runs/evals/20261202T114459832938Z-93d5a2d998ea41eaaf979d804fabec37/results.json) | [traces.json](../.runs/evals/20261202T114459832938Z-93d5a2d998ea41eaaf979d804fabec37/traces.json) |

## 2026-12-02 — Muse Glimmer and GPT-5 mini comparison

2023 GAIA validation runs against the same baseline harness at
`fa5a541`: 20 iterations, 8192 completion tokens per model request, and
10 task workers per model. Both model processes ran concurrently; levels
ran sequentially within each model. Default GAIA prompt and existing agent
policy, including the final-turn reminder. Same four tools and shared
web-search cache as the Gemma runs. No model training or harness changes.

Muse was resolved as `meta-models/Muse-Glimmer-30B`, referenced in the
project tests, using Hugging Face provider selection `auto`. GPT-5 mini
used `gpt-5-mini` through the OpenAI client, without an explicit reasoning
effort override. The OpenAI completion budget includes reasoning tokens.

**Search service limitation:** during these runs, Tavily rejected fresh
searches with HTTP 432 because the configured plan usage limit was
exhausted. A direct diagnostic request confirmed the provider's message.
Cached searches and direct browsing remained available. These results
measure performance with impaired retrieval and cannot isolate model
quality or be compared directly with earlier runs having live search.

**Muse inference limitation:** Hugging Face returned HTTP 402 Payment
Required during Level 1, reporting that prepaid inference credits were
exhausted. All 53 Level 1 executions were saved, including billing failures.
The Muse process was stopped before Level 2 execution; Levels 2 and 3
remain pending restored inference credits. Its Level 1 score is impaired
by both retrieval and inference outages, not a model-quality estimate.

Report times use Africa/Johannesburg (SAST, UTC+02:00).

| Model | Level | Report saved (SAST) | Correct / total | Incorrect | Runtime failures | Accuracy | Tasks with search-limit errors | Evaluation time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `meta-models/Muse-Glimmer-30B` | 1 | 14:00:40 | 14 / 53 | 0 | 39 | 26.4% | 38 | 334.54 s |
| `meta-models/Muse-Glimmer-30B` | 2 | — | Not run: inference credits exhausted | — | — | — | — | — |
| `meta-models/Muse-Glimmer-30B` | 3 | — | Not run: inference credits exhausted | — | — | — | — | — |
| `meta-models/Muse-Glimmer-30B` | **Attempted Level 1 only** | — | **14 / 53** | 0 | 39 | **26.4%** | 38 | — |
| `gpt-5-mini` | 1 | 14:00:38 | 23 / 53 | 27 | 3 | 43.4% | 28 | 322.41 s |
| `gpt-5-mini` | 2 | 14:09:20 | 22 / 86 | 59 | 5 | 25.6% | 66 | 514.98 s |
| `gpt-5-mini` | 3 | 14:16:25 | 1 / 26 | 20 | 5 | 3.8% | 20 | 419.68 s |
| `gpt-5-mini` | **All** | — | **46 / 165** | 106 | 13 | **27.9%** | 114 | — |

Evaluation times exclude initial dataset/attachment preparation. These are single
runs; model variability, differing provider behavior, and changing/cached web
evidence limit causal comparisons. Missing file-reading capabilities count
against the score even when the model reports the limitation successfully.

### Runtime failures and artifacts

- `meta-models/Muse-Glimmer-30B`, Level 1: Q1: Max iterations reached without a final result.; Q3: Model output limit reached.; Q4: Max iterations reached without a final result.; Q5: Max iterations reached without a final result.; Q6: Max iterations reached without a final result.; Q7: Max iterations reached without a final result.; Q8: inference credits exhausted (HTTP 402); Q13: Max iterations reached without a final result.; Q14: Max iterations reached without a final result.; Q16: Max iterations reached without a final result.; Q17: Max iterations reached without a final result.; Q18: Max iterations reached without a final result.; Q19: Max iterations reached without a final result.; Q22: Max iterations reached without a final result.; Q27: Max iterations reached without a final result.; Q28: Model output limit reached.; Q29: Max iterations reached without a final result.; Q31: Max iterations reached without a final result.; Q32: provider context-length limit exceeded; Q33: Max iterations reached without a final result.; Q34: Max iterations reached without a final result.; Q35: Max iterations reached without a final result.; Q37: Model output limit reached.; Q38: inference credits exhausted (HTTP 402); Q39: inference credits exhausted (HTTP 402); Q40: inference credits exhausted (HTTP 402); Q41: Max iterations reached without a final result.; Q42: inference credits exhausted (HTTP 402); Q43: inference credits exhausted (HTTP 402); Q44: inference credits exhausted (HTTP 402); Q45: inference credits exhausted (HTTP 402); Q46: inference credits exhausted (HTTP 402); Q47: inference credits exhausted (HTTP 402); Q48: inference credits exhausted (HTTP 402); Q49: inference credits exhausted (HTTP 402); Q50: inference credits exhausted (HTTP 402); Q51: inference credits exhausted (HTTP 402); Q52: inference credits exhausted (HTTP 402); Q53: inference credits exhausted (HTTP 402) [Results](../.runs/evals/20261202T120040245079Z-7dbba40dda94492b8acd14effbb77c5c/results.json), [traces](../.runs/evals/20261202T120040245079Z-7dbba40dda94492b8acd14effbb77c5c/traces.json).
- `gpt-5-mini`, Level 1: Q16: Max iterations reached without a final result.; Q19: Max iterations reached without a final result.; Q42: Max iterations reached without a final result. [Results](../.runs/evals/20261202T120038427646Z-54ace4ee341c4362a62b590167726afa/results.json), [traces](../.runs/evals/20261202T120038427646Z-54ace4ee341c4362a62b590167726afa/traces.json).
- `gpt-5-mini`, Level 2: Q16: Max iterations reached without a final result.; Q19: OpenAI request failed: BadRequestError.; Q37: Max iterations reached without a final result.; Q39: Max iterations reached without a final result.; Q65: Max iterations reached without a final result. [Results](../.runs/evals/20261202T120920792157Z-53cf114fdc194132a0c0c39e8669ef8a/results.json), [traces](../.runs/evals/20261202T120920792157Z-53cf114fdc194132a0c0c39e8669ef8a/traces.json).
- `gpt-5-mini`, Level 3: Q8: Model output limit reached.; Q11: Max iterations reached without a final result.; Q17: OpenAI request failed: BadRequestError.; Q21: Max iterations reached without a final result.; Q23: Model output limit reached. [Results](../.runs/evals/20261202T121625435323Z-cd2400a58bb44c9980c699df7ab1cb92/results.json), [traces](../.runs/evals/20261202T121625435323Z-cd2400a58bb44c9980c699df7ab1cb92/traces.json).

### Cache audit after the comparison

The shared search cache was enabled at `.runs/cache/web_search.sqlite3` and
contained 961 saved searches. Auditing the GPT-5 mini traces against the stored
keys found 547 search calls: one eligible cached response and 546 missing keys.
There were no expired-key matches. Of the missing keys, 543 had query strings
absent from the cache; three reused a cached query with different parameters.
The recorded outcomes were one successful search, 513 HTTP 432 quota errors,
and 33 other errors.

The cache hashes the exact query after trimming surrounding whitespace together
with all search options, including `max_results`. It does not retrieve evidence
by GAIA task ID or by semantic similarity. Running the same questions with a
different model therefore did not guarantee reuse of Gemma's cached searches.
The cache was functioning, but supplied almost no coverage for GPT-5 mini's
chosen requests. Cache coverage should be checked before subsequent model
comparisons, and retrieval availability recorded alongside the scores.
