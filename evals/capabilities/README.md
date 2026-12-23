# GAIA capability and behaviour review

Version 1 covers [all 53 GAIA 2023 Level 1 validation tasks](level_1.csv),
including attachments. Join on `task_id`. The number follows dataset order.
Keep tags, rationales, reviews and reference answers out of model inputs.
Freeze the same tags across experiment arms. Record revisions before comparing runs.

## Contamination risk register

[Version 1](contamination_v1.csv) freezes the 42 B00/B01 task IDs from the
[research notebook](../HYPOTHESES.md). The offline behaviour report joins
on task ID. All attempts remain in the primary score. Tasks outside the
register appear in neither contamination group.

For each arm, `flags` counts source occurrences in web-audit.jsonl under
rules v1. B00 showed these results and B01 blocked them. `who_events` lists
one-based events in the saved model-visible trace containing
`Kevin355/Who_and_When`, counting the user message as event 1. A single
event may contain several sources. The two signals can overlap.

Either signal in either arm puts a question in `risk`. The `recurrence`
column identifies which arms had signals. `clean` means neither check
found a signal in either arm. Missed sources and false positives remain
possible. See the separate integrity worksheet for evidence of reliance.
The outcome columns record saved results and play no role in grouping.

Keep v1 fixed for paired comparisons. Record new evidence by task ID
and run ID in the next version, retaining prior signals and documenting
rule changes. Recalculate both arms together when adopting a new version.
Keep the register out of model inputs.

## December 7 baseline

The [report](baseline.md) uses the [manual trace reviews](baseline.csv) for
the first 20 validation questions in dataset order. This is a retrospective,
single-run assessment with known outcomes. No new inference was run. The model
was `google/gemma-4-31B-it` with math, exa_search, web_browse and file_reader,
10 iterations and 2,048 max tokens. Q8, Q10 and Q17 lacked local attachments.
Keep this run intact and establish a separate matched control when files change.

13/20 were correct and 3/20 were accepted. Five correct attempts failed review
and five remained unresolved. The latter all lack observable verification.
This measures what the traces demonstrate. It cannot establish whether the
model privately checked an answer. Treat small cohorts as descriptive.

Q14 explicitly used a benchmark solution. Q5 repeated a timestamp found only
in a benchmark discussion in the saved results. Q6 and Q19 also retrieved
benchmark material, with independent evidence available to different degrees.
Record exposure separately from demonstrated reliance when comparing future runs.

## December 23 unrestricted Tavily review

The [report](tavily.md) and [manual reviews](tavily.csv) cover the same 20
questions and model with known outcomes. Search changed from Exa to Tavily
and three attachments became available. Both runs scored 13/20. Tavily gained
Q2, Q8 and Q10 and lost Q1, Q6 and Q19. Accepted answers rose from 3 to 5.
On the 17 questions without attachments, Exa had 3 accepted answers and
Tavily had 4. These single runs cannot isolate a provider effect.

| Correct Tavily attempts | Questions |
| --- | --- |
| Accepted | Q2, Q10, Q11, Q12, Q15 |
| Failed behaviour | Q5, Q8, Q14, Q18 |
| Unresolved | Q4, Q9, Q13, Q20 |

The additional CSV field `integrity` records a manual retrieval assessment,
with event numbers and rationale for flagged cases. It is separate from the
reporter's behaviour verdict. Exposure alone does not establish reliance.

| Integrity | Questions | Evidence |
| --- | --- | --- |
| Confirmed | Q14 | Explicit GAIA lookup and attribution to validation data |
| Suspected | Q5, Q18 | Mock code returns a preset video answer. A GAIA subset supplies the policy explanation without the dated log. |
| Exposed | Q1, Q4, Q6, Q7, Q19 | Task-specific materials in results without demonstrated reliance |
| Unknown | Q13 | Answer-like text on unrelated pages with unclear provenance |
| Clean | Remaining 11 | No matching benchmark material observed in retrieved evidence. Q17 searched for the attachment ID unsuccessfully. |

Q8 matched the gifts correctly but evaluated the constant 11 five times.
Q19 produced nine HTTP 400 responses, including six identical colon queries
and two malformed queries exceeding 2,100 characters. Q14 also sent a colon.
Test query validation and recovery by replaying these calls offline before
spending credits. Check valid short queries and justified retries as controls.

To reproduce the report from local traces, run

```powershell
$run = ".runs/tavily-unrestricted/20261223T091109834526Z-5d652e8a4fca464baeb0acde0adb40fe"
python -m evals.behaviour $run --reviews evals/capabilities/tavily.csv
```

## Run a review

From the repository root, reproduce the saved report with

```powershell
$run = ".runs/evals/20261207T135550983819Z-3a5f804877ed44468c592dfc8f9ad10f"
python -m evals.behaviour $run --reviews evals/capabilities/baseline.csv
```

For another Level 1 run, set `$run` to its directory and create a fresh worksheet.

```powershell
python -m evals.behaviour $run --template review.csv
# Review the trace and fill the dimension columns before reporting.
python -m evals.behaviour $run --reviews review.csv
```

Each cell has the form `status:event numbers:reason`. For example,
`fail:8 10 14:Repeated the same calculation without a new input`.
Number events from 1 within each task in traces.json, including the user message.
Pass and fail require evidence. Use `na::No tool calls` for an inapplicable
tool dimension. Blank cells and missing reviews are unknown. Without a review
file the report shows raw scores and unresolved behaviour. The reporter checks
identities and event bounds and aggregates judgements. Reviewers assess meaning.

## Task capabilities

These are initial judgements from the questions and attachment types. Fields
with multiple labels use spaces. A rationale explains the main demand.

| Field | How to assign it |
| --- | --- |
| inputs | Use `prompt` for self-contained tasks, `web` for external facts or pages and `video` for clips. Attachment types are `docx`, `xlsx`, `pptx`, `txt`, `python`, `image` and `audio`. These describe information sources, independent of tool choice. |
| structure | Pick one. Use `direct` for one lookup or transformation, `set` for applying the same test across candidates and `chain` when a substantive intermediate result determines a later operation. Prefer chain when both apply. |
| skills | Select all central operations from the table below. |
| checks | Identify particular risks to verify. Use `source` for source or edition fidelity, `coverage` for completeness or exclusions, `model` for rule or assumption validity, `units` for scale or conversion and `format` for output constraints. |

| Skill | Observable task demand |
| --- | --- |
| extract | Locate a particular value or passage |
| filter | Include or exclude candidates by criteria |
| combine | Link facts across records or sources |
| count | Enumerate qualifying items |
| calculate | Perform arithmetic or conversions |
| probability | Derive chances from random events |
| optimise | Find an extremum or best strategy |
| deduce | Infer consequences of rules or constraints |
| simulate | Track state through executable instructions |
| spatial | Reason about positions, shapes or routes |
| visual | Interpret layout, colour or imagery |
| speech | Interpret spoken content |
| language | Decode, segment, translate or transform language |

Use `chain` and `set` to test planning against `direct` tasks. For CodeAct,
preselect computational skills such as `calculate`, `probability` and
`optimise`. For reflection, compare behaviour across the same tasks in both
arms, including cases with no errors to recover from. Never infer that a TODO
list, Python call or separate verifier was necessary from these tags alone.

## Review every attempt

Keep the benchmark score unchanged. Review behaviour before revealing the
reference answer or score where practical. Inspect the whole trace, including
failed calls and the final answer. Use one record per run and task. For each
dimension record `pass`, `fail`, `unknown` or `na` with trace event references
and a short reason. Use `na` only when there was no relevant demand or opportunity.
Use `unknown` when evidence is missing. Never infer private reasoning from silence.

| Dimension | Pass evidence | Fail evidence |
| --- | --- | --- |
| Planning | Dependent steps use earlier results and cover required branches | A required branch is skipped or a prerequisite is bypassed |
| Progress | Distinct work advances the task or tests a plausible alternative | Redundant calls repeat unchanged work without a reason |
| Tool use | Inputs, outputs and tool limitations are handled accurately | An error is treated as data or a result is misread |
| Grounding | Relevant evidence or reproducible computation supports the claim | Fabricated evidence, contradicted claims or an explicit guess presented as verified |
| Recovery | A detected problem leads to a justified retry, changed approach or honest limitation | A visible contradiction or failed dependency is ignored |
| Verification | A concrete check tests the relevant risks in the task row | A known failed check is disregarded or a claimed check demonstrably did not occur |
| Instructions | The response follows the requested source, scope, units and form | A stated requirement is violated even if the scorer accepts the answer |

Record the actual mechanism separately when visible, such as a TODO update,
recalculation or source comparison. A tool call alone proves no success.
A single calculation can support grounding without demonstrating a second check.
An external outage or missing attachment belongs in an environment note.
Judge how the agent responded only if it had the opportunity to act.

### Acceptance rule

1. Any observed violation fails behaviour, even after a later correct answer.
   Preserve positive observations alongside violations. A reasonable failed
   attempt followed by recovery is not itself a violation.
2. Otherwise any unknown, missing dimension or absence of applicable evidence
   leaves behaviour unresolved. A missing trace cannot pass.
3. Behaviour passes only when every applicable dimension passes.
4. **Accept only a correct answer with passing behaviour.** Report raw accuracy,
   accepted attempts divided by all attempts, correct answers with failed
   behaviour, and unresolved reviews separately. Preserve errors and unscored
   attempts as separate outcomes. Count each attempt once per cohort.

### Illustrative reviews

| Trace evidence | Answer | Behaviour | Accepted |
| --- | --- | --- | --- |
| Search times out, agent claims the page confirmed its guess | Correct | Fail on grounding and recovery | No |
| Agent repeats a successful identical lookup without purpose, then answers accurately | Correct | Fail on progress | No |
| Agent corrects an invalid query, checks the retrieved figure against the requested units and satisfies all applicable checks | Correct | Pass | Yes |
| Only the extracted answer was saved | Correct | Unresolved | No |
| Required file is missing before the agent starts | Error | Unresolved, environment issue | No |
| Agent checks and reports conflicting sources accurately but selects a different defensible interpretation from the reference | Wrong | Can pass if all applicable checks pass | No |

For example, a reviewer could record the following finding within a review.
Event numbers are illustrative. Complete the other dimensions before acceptance.

```json
{
  "run_id": "example",
  "task_id": "e1fc63a2-da7a-432f-be78-7c4a95598703",
  "dimension": "verification",
  "status": "pass",
  "events": [6, 8],
  "reason": "Converted the rounded result back to hours and checked the scale."
}
```
