# Leitibolo research notebook

## 2026-12-23 | How much does the harness help a fixed model?

**Decision: B01 is the standard for H02–H06.** Use the existing controlled
run as the reference. B00 is retained for historical comparison. See the
[handoff](HANDOFF.md) for the next offline review.

Target 30 accepted and 34 correct out of 42 non-visual Level 1 tasks. Keep
runtime failures in the denominator. Review successes and failures using the
[same rubric](capabilities/README.md). A correct answer with failed or missing
behaviour evidence receives no acceptance credit.

### Baselines

| ID | Web observations | Status | Raw | Accepted | Run ID |
| --- | --- | --- | --- | --- | --- |
| B00 | Unrestricted, audit only | Scored | 27/42 | Pending review | `20261223T095535946308Z-39047d6adf1a4f7b8a35cc5871187c77` |
| B01 | Controlled, remove flagged sources | Reviewed | 27/42 | 12/42 | `20261223T100049169499Z-54702762fead478a81e7b4582f545b7f` |

**Control hypothesis.** Removing benchmark material from search and browsing
will reduce observable reliance on published solutions. Raw accuracy may fall.
Count confirmed and suspected reliance separately in each arm. Review the
flagged sources for false positives and the visible traces for missed leaks.
Record blocked sources separately from exposure. A match alone cannot prove use.

Freeze the question IDs and order, Gemma 4 31B IT, provider, prompt, tool set,
10 turns, 2,048 output tokens, one worker, grading and cache policy. Run both
arms close together. Shared cached observations reduce traffic but different
queries, live updates and model sampling can still change results. Compare
paired transitions, elapsed task time, tool calls, cache hits and misses.
Record token usage only when measured. Retain B01 as the reference for H02–H06.

The prior [Exa](capabilities/baseline.md) and [Tavily](capabilities/tavily.md)
reviews cover 20 mixed tasks. Use them for filter development only. Label the
previously reviewed tasks when interpreting results on the 42-task cohort.

### Offline filter check | 2026-12-23

Replayed 20 Exa and 20 Tavily traces using observation rules v1.

| Saved run | Matched source occurrences | Questions flagged |
| --- | ---: | --- |
| Exa, December 7 | 9 | 5, 6, 14, 18, 19 |
| Tavily, December 23 | 18 | 1, 4, 5, 6, 7, 14, 18, 19 |

The rules detected all eight Tavily tasks previously marked exposed, suspected
or confirmed. Exa Q18 also returned a GAIA subset. Inspect each retained source
before declaring a task clean. These traces informed the rules and provide
no independent estimate of recall. The Q14 clue appeared on an unrelated
domain, which illustrates why URL filtering alone is insufficient.
Replay cannot predict what the model would have searched next.

### Paired runs | 2026-12-23

Ran B00 then B01 on the same 42 cached tasks with all five local attachments.
Used the working tree based on `ee1ba85` including uncommitted evaluation changes,
Gemma 4 31B IT via Hugging Face auto, math, Tavily, web browsing and file reading.
Both arms used the frozen limits above and rules v1. The local comparison is
`.runs/paired-comparison.json`. Each run lives under `.runs/<arm>/<run ID>`.

| Metric | B00 | B01 |
| --- | ---: | ---: |
| Raw accuracy | 64.3% | 64.3% |
| Correct / wrong / runtime errors | 27 / 13 / 2 | 27 / 10 / 5 |
| Output limit / turn exhaustion | 1 / 1 | 2 / 3 |
| Tool calls | 114 | 128 |
| Search cache hits / misses | 5 / 77 | 21 / 71 |
| Page cache hits / misses | 0 / 6 | 2 / 3 |
| Summed task seconds | 316.2 | 312.9 |
| Flagged source occurrences | 25 visible | 24 blocked |
| Tasks with at least one flag before filtering | 10 | 10 |

No grading errors or unscored tasks. Both arms solved 24 of the same tasks.
Using original GAIA question numbers, B01 gained Q33, Q46 and Q51 and lost
Q18, Q49 and Q52. Q46 went from turn exhaustion to correct. Q52 went from
correct to turn exhaustion. Q3, Q32 and Q39 went from wrong to runtime errors.
Q37 hit the output limit twice. Eight questions were wrong twice.

Five B00 successes had flagged evidence (Q18, Q19, Q25, Q48 and Q50).
Only Q18 lost correctness in B01. Replaying the model-visible traces found
25 matches in B00 and zero in B01 under the same rules. This checks removal
of detected material only. Queries and retrieved sources differed, B01 reused
the warm cache, and there was one trial per arm. No causal conclusion about
accuracy or reliance is warranted. Token usage was unavailable.

### Matched contamination cohorts, 23 December

The [v1 register](capabilities/contamination_v1.csv) combines audit flags
and visible Who_and_When results across both baselines. The same 26 tasks
form the clean cohort in each arm. B00 acceptance awaits behaviour review.

| Cohort | B00 correct | B01 correct | B01 accepted |
| --- | --- | --- | --- |
| All | 27/42 (64.3%) | 27/42 (64.3%) | 12/42 (28.6%) |
| Clean under v1 | 19/26 (73.1%) | 19/26 (73.1%) | 9/26 (34.6%) |
| Historical risk | 8/16 (50.0%) | 8/16 (50.0%) | 3/16 (18.8%) |

Of 16 questions with risk signals, 12 triggered in both arms, Q13 and
Q50 only in B00, and Q23 and Q37 only in B01. Audit flags alone recurred
on 9 of 11 B00 questions. The combined screen recurred on 12 of 14.
Shared cache entries limit what this says about fresh searches.

Within the clean cohort, B01 gained Q33 and Q46 and lost Q49 and Q52.
Only 12 of the 26 clean questions carry the web input tag. Both arms
scored 9/12 on that subset. Differences between cohorts can reflect
task mix and difficulty. Use the fixed groups to track paired changes.

### B01 offline review, 23 December

The retrospective [worksheet](capabilities/b01.csv) and [report](capabilities/b01.md)
cover all 42 attempts with outcomes available. Of 27 correct answers, 12
passed (28.6% of all attempts), four failed and 11 remained unresolved.
Q8 and Q46 repeated successful calls. Q23 repeated rejected calculations
and misread house positions. Q24 printed Guava twice including the required
answer line. Missing observable verification affected ten unresolved successes.
Q53 left conflicting nationality labels unexplained.

Q3 reached the output limit with only the user message saved. Q37 reached
it after an unsupported expression and a search. Q32 and Q39 exhausted
ten turns on searches. Q52 repeated an oversized sum before computing four
column totals and running out of turns. No partial answer was scored.

Manual inspection found Who_and_When task material on Q39, Q41, Q42,
Q47 and Q51 despite zero replay matches. Q47 explicitly appealed to benchmark
details when choosing the dataset's 100 over conflicting enrollment evidence.
The other four show exposure only. Q13 has unclear provenance. Q23's explicit
benchmark query returned nothing. Integrity is recorded separately.
Review B00 independently before comparing reliance. Keep the system prompt
fixed. Test any filter change separately from harness experiments.

The B01 audit blocked a Who_and_When result on Q25 by task ID. Version 1
has no rule for that repository or matching question text. Replaying the
same rules cannot detect sources missed for those reasons.

### Experiments

Test each change independently against B01 before combining improvements.
Record regressions on previously accepted tasks as well as gains.

| ID | Hypothesis and intervention | Primary measure | Status |
| --- | --- | --- | --- |
| H01 | Clearer system instructions improve constraint adherence | Instruction failures on format and unit tasks | Retired, prompt fixed |
| H02 | Progress monitoring reduces ineffective retries | Repeated calls and turn exhaustion per task | Planned |
| H03 | A TODO tool reduces missed dependencies | Planning failures on chain and set tasks | Planned |
| H04 | Sandboxed CodeAct improves computation | Accepted rate on calculate, probability and optimise tasks | Planned |
| H05 | Evidence-based reflection improves recovery | Recovery failures and accepted rate across matched tasks | Planned |
| H06 | Answer verification catches unsupported submissions | Correct-but-failed count and lost correct answers | Planned |

### Entry template

- Date, experiment ID, revision, control and treatment run IDs
- Prediction, single change, target cohort and decision criterion
- Correct, accepted, unresolved, integrity findings and paired regressions
- Tool calls, cache hits/misses, task seconds, token usage if available
- Evidence links, limitations, decision and next test

### Redundant calls baseline

Offline review of B01 on 23 December 2026 flagged 5 of 128 tool calls
(3.91%) across 42 traces. Arithmetic repeated on Q1 and Q8, Q23 repeated
two file reads, and Q46 repeated a web search. The Tavily and Python
playground run `b0ab4911-da4d-43e6-bed7-7bf77e54b9f5` flagged 0/3 on Q1
versus B01's 1/4. Both missed the requested answer units. Compare matched
runs on flagged calls, total calls and accepted answers before attributing
any change to tool selection.

### B03 on 23 December 2026

B03 used Tavily and internet-enabled stateful Python on the same 42 task
IDs in the same order as B01. Model, provider, prompt, turn limit, token
limit and worker count matched. Only Tavily observations were filtered.
The harness uploaded each attachment and verified the bytes before asking
the question. No planning or reflection instruction was added.

The initial run `20261223T160639850988Z-c42dfe82fd7547f0a576f1081c124744`
scored 28/42 including a pre-model E2B upload failure on Q8. Its first model
attempt in `20261223T155942901158Z-cfe1ace3844d4045b9ab3695017ca6cb` passed.
The combined local report is in `.runs/b03-reviewed-uploads/`. It retains
the upload error in metadata. No model answers were retried for grading.

| Measure | B01 | B03 with verified uploads |
|---|---:|---:|
| Raw correct | 27/42 | 29/42 |
| Attachment questions correct | 4/5 | 5/5 |
| Runtime errors | 5 | 4 |
| Tool calls | 128 | 128 |
| Potential repeats | 5 | 4 |
| Total task seconds, rounded | 313 | 652 |

B03 gained Q18, Q30, Q47, Q49 and Q52 and lost Q2, Q29 and Q51.
The model made 35 Python calls across 12 questions and 93 searches.
It used both tools on Q1 and Q29. Neither passed. Q52 reused a dataframe
across calls but repeated a calculation. On Q32 it searched six times
without using Python. These observations limit the evidence for code-based
planning. The time comparison excludes the failed upload and includes
provider latency and cache effects.

The Who_and_When source appeared in one or both arms on Q39, Q41, Q42,
Q46, Q47 and Q51. Excluding these six from both arms yields 24/36 for B01
and 26/36 for B03. This sensitivity check only covers a known source.
Behaviour and integrity review for B03 remain pending.

### B09 on 23 December 2026

The bridge tests whether keeping web results in Python lets the model
combine dependent searches and calculations with fewer model calls and
less input context. Compare with B06 at the same reasoning and turn budget.

The [paired results](RESULTS.md#2026-12-23--b09-host-web-functions-inside-python)
show no reduction in model-facing tool calls (185 each). Input tokens rose
8.3% and raw accuracy fell by one question. Q32 passed after 14 Python
calls, eight searches and one browse. Q47 also improved but both arms saw
Who_and_When material there. B09 lost Q1, Q8 and Q51. Accepted scores
remain pending.

Keep B06 as the stronger raw comparison. The bridge also added a host page
reader, changed the web instructions and extended the cell timeout from
20 to 60 seconds. Shared cache state, direct sandbox traffic outside the
audit and single runs limit attribution. A follow-up could hold the web
tools and timeout fixed and vary only how the model receives observations.
