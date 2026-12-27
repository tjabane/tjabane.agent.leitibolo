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

## 2026-12-23 — B03 gained two correct answers over B01

Raw accuracy increased by **4.76 percentage points** on the same 42 non-visual
GAIA Level 1 validation questions after retrying one failed attachment upload.
The original B03 run gained 2.38 percentage points. Both comparisons include
runtime failures in the denominator.

| Configuration | Correct | Raw accuracy | Change vs B01 | Runtime errors |
| --- | ---: | ---: | ---: | ---: |
| B01 with four tools | 27/42 | 64.29% | — | 5 |
| B03 original | 28/42 | 66.67% | +2.38 pp | 5 |
| B03 with Q8 upload recovered | 29/42 | 69.05% | +4.76 pp | 4 |

B03 replaced math, browsing and file reading with stateful, internet-enabled
Python in E2B and retained Tavily search. Both runs used `google/gemma-4-31B-it`,
one worker, ten turns, 2,048 output tokens per request and the same GAIA prompt.
No planning or reflection instructions were added.

The Q8 upload failed before the model saw the question. Its first model attempt
after the retry passed. With all uploads verified, B03 gained Q18, Q30, Q47,
Q49 and Q52 and lost Q2, Q29 and Q51. Attachment accuracy rose from 4/5 to 5/5.
Both configurations made 128 tool calls. Summed task time rose from 313 to
652 seconds, excluding the failed upload.

This is one paired comparison. B03's behaviour and integrity review is pending.
Direct Python requests bypassed the search filter. Excluding the six questions
where either run saw the known Who_and_When source left B01 at 24/36 and B03
at 26/36. See the [research notebook](HYPOTHESES.md) for run IDs and review notes.

## 2026-12-23 — B04 with code-first guidance and five workers

B04 scored **31/42 (73.81%)**, up 4.76 percentage points from B03 with
verified uploads. It gained Q2, Q6 and Q37 and lost Q47. All five attachment
questions passed. Q39 reached the ten-turn limit. The other ten misses
were wrong answers.

| Metric | B03 | B04 |
| --- | ---: | ---: |
| Correct | 29/42 | 31/42 |
| Runtime errors | 4 | 1 |
| Questions using Python | 12 | 18 |
| Questions using both tools | 2 | 7 |
| Potential repeats / total calls | 4/128 | 2/138 |
| Summed task seconds | 652 | 466 |
| Workers | 1 | 5 |

B04 prepended code-first guidance to the same GAIA instructions and used
five workers. The model, provider, turn and token limits, tools and task order
matched B03. Wall time was about 120 seconds. The two changes and run-to-run
variation limit attribution to the prompt alone. Excluding Q39, Q41, Q42,
Q46, Q47 and Q51 where either arm saw Who_and_When material gives B03
26/36 and B04 29/36. These are raw scores pending integrity and behaviour review.

Run `20261223T161902025641Z-1e2cd2f169334a818e91f1faff12441c` under
`.runs/b04/` includes the trace viewer, comparison.csv and generated Python.

## 2026-12-23 — B05 with high reasoning and 8,192 output tokens

B05 scored **30/42 (71.43%)**, one fewer correct than B04 (31/42, 73.81%).
Both used five workers, the same code-first prompt, model, two tools, task
order and ten-turn limit. B05 changed both effort and the per-request
output limit. A single paired run cannot isolate the effect of either change.

| Measure | B04 | B05 |
| --- | ---: | ---: |
| Correct attachment answers | 5/5 | 3/5 |
| Wrong answers | 10 | 8 |
| Runtime errors | 1 | 4 |
| Python calls | 46 | 29 |
| Tavily calls | 92 | 119 |
| Questions using Python | 18 | 11 |
| Questions using both tools | 7 | 5 |
| Potential repeats | 2 | 3 |
| Input tokens | 737,327 | 996,057 |
| Output tokens | 30,838 | 154,597 |
| Reported reasoning tokens | 0 | 133,682 |
| Approximate wall seconds | 120 | 246 |

B05 gained Q3, Q16, Q29 and Q51 and lost Q6, Q23, Q25, Q37 and Q46.
All five uploads verified. Q23 returned an unexecuted code block. Q25 counted
literal mentions instead of slides naming crustaceans. Q7, Q39, Q42 and Q46
used all ten turns. No output-limit errors occurred.

Excluding Q13, Q39, Q42, Q47 and Q51 where either of these two runs saw
Who_and_When material gives 30/37 for B04 and 28/37 for B05. This paired
subset differs from the B03 comparison. Full integrity review remains pending.

Run `20261223T163056057985Z-3de47001b8a246ddbc25ba512ce99be9` under
`.runs/b05/` contains the trace viewer, comparison.csv and generated Python.
Reproduce with `uv run --env-file .env python -X utf8 -m evals --b04 --reasoning-effort high --max-tokens 8192 --concurrency 5 --output-dir .runs/b05`.

## 2026-12-23 — B06 with a 15-turn limit

B06 scored **32/42 (76.19%)**, up two correct answers and 4.76 percentage
points from B05. The run used the B04 prompt, high reasoning, 8,192 output
tokens and five workers. The only configuration change from B05 was
`--max-iterations 15`. The default remains ten.

| Measure | B05 | B06 |
| --- | ---: | ---: |
| Correct | 30/42 | 32/42 |
| Attachment questions correct | 3/5 | 5/5 |
| Runtime errors | 4 | 4 |
| Tool calls | 148 | 185 |
| Potential repeats | 3 | 8 |
| Input tokens | 996,057 | 1,465,069 |
| Output tokens | 154,597 | 231,138 |
| Reported reasoning tokens | 133,682 | 199,856 |
| Approximate wall seconds | 246 | 340 |

B06 gained Q1, Q23, Q25, Q39 and Q46 and lost Q3, Q49 and Q50.
Only Q39 (turn 13) and Q52 (turn 12) were correct after ten turns.
Q52 already passed in B05. Q32 was wrong on turn 12. Q7, Q42 and Q50
each made 15 searches without a final answer. Q49 hit the output limit.
All five uploads were verified.

Excluding Q13, Q39, Q41, Q42, Q47 and Q51 where either arm saw
Who_and_When material leaves 27/36 for B05 and 28/36 for B06.
These are raw scores pending behaviour and integrity review.
One run per setting gives limited evidence for attributing gains to the cap.

Run `20261223T163902295814Z-4b300ae4371a47068527b096030751f7` under
`.runs/b06/` contains the trace viewer, comparison.csv and generated Python.
Reproduce with `uv run --env-file .env python -X utf8 -m evals --b04 --reasoning-effort high --max-tokens 8192 --max-iterations 15 --concurrency 5 --output-dir .runs/b06`.

## 2026-12-23 — B07 with default reasoning and 20 turns

B07 scored **30/42 (71.43%)**, one fewer correct than B04 (31/42, 73.81%).
Both runs used the same 42 questions, model, provider, code-first prompt,
two tools, 2,048 output tokens and five workers. Only the turn limit and
its corresponding prompt reminder changed. The default remains ten turns.

| Measure | B04 | B07 |
| --- | ---: | ---: |
| Correct attachment answers | 5/5 | 5/5 |
| Wrong answers | 10 | 12 |
| Runtime errors | 1 | 0 |
| Python calls | 46 | 46 |
| Tavily calls | 92 | 114 |
| Potential repeats | 2 | 1 |
| Input tokens | 737,327 | 1,219,099 |
| Output tokens | 30,838 | 31,417 |
| Approximate wall seconds | 120 | 145 |

B07 gained Q29 and Q47 and lost Q6, Q24 and Q37. Four questions went
beyond ten turns. Q29 passed on turn 16 and Q50 passed on turn 13.
Q50 already passed in B04. Q32 and Q42 missed on turns 13 and 14.
All five uploads verified. Excluding Q13, Q39, Q41, Q42, Q46, Q47 and
Q51 where either arm saw Who_and_When material leaves B04 at 28/35
and B07 at 26/35. These are raw scores pending integrity and behaviour review.

Run `20261223T164350791453Z-bdec68252edc4b1c8174cc271e717d47` under
`.runs/b07/` includes the trace viewer, comparison.csv and generated Python.
With MODEL_REASONING_EFFORT unset, reproduce with
`uv run --env-file .env python -X utf8 -m evals --b04 --model google/gemma-4-31B-it --max-tokens 2048 --max-iterations 20 --concurrency 5 --output-dir .runs/b07`.

## 2026-12-23 — B08 with high reasoning and 20 turns

B08 scored **29/42 (69.05%)**, three fewer correct than B06 (32/42,
76.19%). Both used the B04 prompt, high reasoning, 8,192 output tokens
and five workers. Only the turn limit and its prompt reminder changed.
B07 used 20 turns with default reasoning and 2,048 tokens and scored 30/42.

| Measure | B06 | B08 |
| --- | ---: | ---: |
| Correct attachment answers | 5/5 | 3/5 |
| Wrong answers | 6 | 11 |
| Runtime errors | 4 | 2 |
| Python calls | 36 | 37 |
| Tavily calls | 149 | 145 |
| Potential repeats | 8 | 9 |
| Input tokens | 1,465,069 | 1,841,046 |
| Output tokens | 231,138 | 206,257 |
| Reported reasoning tokens | 199,856 | 175,265 |
| Approximate wall seconds | 340 | 347 |

B08 gained Q49 and Q50 and lost Q1, Q2, Q8, Q25 and Q51. Both gains
finished within 15 turns. Q46 passed on turn 16 after passing in B06
on turn 10. Q7 missed on turn 20 and Q42 exhausted all 20 turns.
Q2 hit the output limit. All five attachment uploads verified.

Excluding Q41, Q42, Q46, Q47 and Q51 where either run saw Who_and_When
material leaves B06 at 29/37 and B08 at 27/37. These are raw results
pending integrity and behaviour review. The paired runs do not establish
a causal effect of increasing the turn limit.

Run `20261223T165201686034Z-c6618fa821cc4bd2b92e3019533ae0cf` under
`.runs/b08/` includes the trace viewer, comparison.csv and generated Python.
Reproduce with `uv run --env-file .env python -X utf8 -m evals --b04 --model google/gemma-4-31B-it --reasoning-effort high --max-tokens 8192 --max-iterations 20 --concurrency 5 --output-dir .runs/b08`.

## 2026-12-23 — B09 host web functions inside Python

B09 scored **31/42 (73.81%)** against the saved B06 **32/42 (76.19%)**.
Task IDs and order matched across all 42 non-visual Level 1 questions.
Both used `google/gemma-4-31B-it`, provider `auto`, high reasoning, 15 turns,
8,192 output tokens per request, five workers and controlled web observations.
Both retained internet-enabled persistent E2B and verified all five uploads.
There were no grading errors or unscored tasks.

| Measure | B06 | B09 |
| --- | ---: | ---: |
| Correct attachment answers | 5/5 | 4/5 |
| Wrong answers | 6 | 7 |
| Runtime errors | 4 | 4 |
| Model responses | 219 | 225 |
| Model-facing tool calls | 185 | 185 |
| Python calls | 36 | 185 |
| Tavily calls (hits / misses) | 149 (39 / 110) | 187 (37 / 150) |
| Host browse calls (hits / misses) | 0 | 22 (9 / 13) |
| Sources blocked | 45 | 47 |
| Potential repeats / all calls | 8/185 | 25/394 |
| Input tokens | 1,465,069 | 1,586,505 |
| Output tokens | 231,138 | 234,911 |
| Reported reasoning tokens | 199,856 | 204,043 |
| Total task seconds, rounded | 1,559 | 2,084 |
| Approximate wall seconds | 340 | 441 |

B09 gained Q32 and Q47 and lost Q1, Q8 and Q51. Q1 returned 17000
instead of 17 thousand hours. Q8 returned Alex instead of Fred despite
a verified upload. Q37 and Q49 hit the output limit. Q42 and Q50 used all
15 turns. Failures count in the denominator. The trace-only change to
retain partial output on token exhaustion landed after launch.

Only `run_python` was exposed. All 209 child calls had paired results,
including four browse errors. Repeat flags covered 16 searches, two
browse calls and seven Python calls. Excluding Q39, Q41, Q42, Q47 and Q51
where either arm's tool results contained Who_and_When leaves B06 at
29/37 and B09 at 28/37. This check cannot establish reliance. Raw scores
await behaviour and integrity review.

The [B06 control](../.runs/b06/20261223T163902295814Z-4b300ae4371a47068527b096030751f7/results.json)
and [B09 report](../.runs/b09/20261223T171118682872Z-cc0dd697ecab4ca6b45da8230929a5ff/results.json)
are local. The B09 directory includes traces, viewer, comparison.csv and
generated Python. Reproduce on the B09 changes to `1c19a1a` with
`uv run --env-file .env python -X utf8 -m evals --b09 --model google/gemma-4-31B-it --reasoning-effort high --max-tokens 8192 --max-iterations 15 --concurrency 5 --output-dir .runs/b09`.


## 2026-12-27 — Full Level 1 (53 tasks) after tools cleanup on LocalSandboxSession

Evaluated all **53 GAIA Level 1 validation tasks** (including all file,
spreadsheet, image, audio, and video tasks) on `refactor/tools-cleanup`
at revision `fd59975`, using `google/gemma-4-31B-it` (`provider: auto`),
`LocalSandboxSession` (stateful, internet-enabled), `CODE_TODO_PREFIX` +
`GAIA_PROMPT`, `max_iterations=15`, `max_tokens=8192`, `concurrency=5`,
and `controlled` web auditing.

Tools exposed: `web_search`, `run_python`, `todo`, `think`, and unified
`media_reader` (`GeminiMediaProvider`). Redundant tools (`FileReaderTool`,
`MathTool`, `WebBrowseTool`, `ExaSearchTool`, `ShellTool`) were removed.

**Score:** **38 / 53 (71.70%)** overall (**38 / 48 = 79.17%** excluding
the 5 HF client/provider errors). No grading errors, unscored tasks, or
sandbox/media tool failures were recorded.

| Measure | Value |
| --- | ---: |
| Correct / total | 38 / 53 (71.70%) |
| Wrong answers | 10 |
| Runtime errors (HF client / model JSON) | 5 |
| Video tasks (Q5, Q27, Q34) | 3 / 3 |
| Audio tasks (Q31, Q45) | 2 / 2 |
| Static image tasks (Q17, Q22) | 1 / 2 |
| File & spreadsheet tasks (Q8, Q10, Q23, Q25, Q28, Q35, Q52) | 6 / 7 |
| Model responses | 447 |
| Tavily calls (hits / misses) | 112 (36 / 76) |
| Sources blocked | 26 |
| Input tokens | 2,373,325 |
| Output tokens | 129,537 |
| Reported reasoning tokens | 0 |
| Approximate wall seconds | 459 |

Failure breakdown:
- **Runtime errors (5):** Q06, Q32, Q33, and Q50 returned empty
  completions (`Completed response contained no model answer.`); Q07
  failed with `JSONDecodeError` on malformed model tool-call arguments.
- **Final-turn raw tool-call leaks (2):** Q28 (`call:think{...}`) and
  Q39 (`call:web_search{...}`) emitted text tool calls on the final turn
  (`tool_choice="none"`).
- **Wrong answers (8):** Q03 (`100` vs `3`), Q14 (`Vietnam` vs
  `Guatemala`), Q17 (`Ne2+` vs `Rd5`), Q29 (`Not mentioned` vs
  `Louvrier`), Q37 (`12000` vs `16000`), Q40 (`Honolulu, Quincy` vs
  `Braintree, Honolulu`), Q42 (wrong book title), and Q51 (`Yamasaki,
  Uehara` vs `Yoshida, Uehara`).

Local artifacts: [results.json](../.runs/l1-all-local/20261227T162355401093Z-26f6ab7cd57942be824fcfa6added44e/results.json) and [traces.json](../.runs/l1-all-local/20261227T162355401093Z-26f6ab7cd57942be824fcfa6added44e/traces.json).
