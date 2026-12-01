# Design note: verify candidate answers before returning them

Status: removed on 2026-12-01. The remainder of this document preserves the
experimental design and implementation history; it does not describe the current
runtime.

## Decision: remove the runtime verifier

The separate model-based verifier was intended to catch incorrect candidates
before they became final answers. We are removing the gate because these trials
did not establish a reliable correctness signal, and the gate sometimes prevented
usable answers from reaching evaluation.

- **False acceptance:** Gemma, Qwen3-235B, and GPT-5 verifier experiments accepted
  `17000` on the Moon task when the required answer in thousand hours was `17`.
  GPT-5 also accepted the full Doctor Who scene heading instead of the requested
  location. A structurally valid JSON verdict did not ensure a correct judgment.
- **Rejection of a correct answer:** GPT-5-mini produced `3` for ping-pong, but
  GPT-5 rejected both candidates, ultimately citing extra answer text/labels.
  That made the task a runtime error instead of allowing the answer extractor
  and offline scorer to assess the correct number. The first rejection also
  identified a genuine reasoning issue; the revised candidate's rejection was
  only about format.
- **Limited demonstrated benefit:** GPT-5 caught a Moon answer of `171`, but the
  agent had no turns left to revise. It also prompted a better pace calculation
  in a passing trial where the final number was already `17`. In the five-trial
  GPT-5-verifier run, no wrong final number was successfully corrected to `17`.
- **Additional failure modes and latency:** Hosted verdicts sometimes contained
  invalid JSON. Revision and turn limits turned rejected candidates into errors.
  Verification required extra model requests; the five Moon trials with GPT-5
  verification took about 442 seconds of total task execution time. This is not
  a measurement of verifier-only overhead or a controlled latency comparison.

Evidence from the saved runs:

| Agent / verifier | Selection | Recorded outcome |
| --- | --- | --- |
| Gemma / Gemma | Four previously failing tasks | 1 pass, 3 wrong; every candidate accepted |
| Gemma / Gemma | Moon, five trials | 3 passes, 1 wrong, 1 turn-limit error |
| Gemma / GPT-5 | Moon, five trials | 2 passes, 1 wrong, 2 verification errors |
| GPT-5-mini / GPT-5 | Four previously failing tasks | 0 scored passes, 3 mismatches, 1 verification error |

The last row is not four substantive reasoning failures: ping-pong produced the
correct number but was blocked, and the paper title differed from the reference
only by a hyphen. We are keeping scorer limitations separate from runtime model
failures. These are small, selected, non-controlled experiments with changing
models, prompts, cached retrieval, and token budgets; they do not prove that
verification cannot work in general.

Reports and full traces remain in these local run directories:

- `.runs/evals/20261201T155356743269Z-f46c92cd43c546609871a7a3a57ecf5f`
- `.runs/evals/20261201T155908500188Z-3831a4ce65844077af8edda915add764`
- `.runs/evals/20261201T162304027908Z-d3ef95727d7845358392f4d02b43706b`
- `.runs/evals/20261201T164037742034Z-76862e6c484749bcafa1a0a65ff0cc6a`

The agent now returns its completed response directly. Offline extraction and
DeepEval grading remain responsible for measuring outcomes. The OpenAI client,
its general structured-output support, ordinary policy self-check instructions,
and historical artifacts are retained. A future verifier should demonstrate
correction rates, false accepts/rejects, and cost/latency on fixed tasks before
being made a mandatory runtime gate again.

## Motivation

The marathon task produced the correct scaled quantity during tool execution but
returned the final number in the wrong units. It also continued making calculator
calls after enough information was available.

Hypothesis: an explicit verification stage that checks a candidate solution
against the original question and available evidence can improve final-answer
correctness. Whether it reduces unnecessary calls is a separate outcome to
measure; verification after a candidate answer cannot directly prevent calls
already made before that candidate.

## Proposed workflow

```text
Question -> agent/tool loop -> candidate answer -> verifier
                                                   |
                              pass -> return answer
                              fail -> feedback into agent context
                                          |
                                     resume agent/tool loop
                                          |
                                     revised candidate -> verifier
```

A completed model response becomes a candidate rather than immediately becoming
the harness's final result. The harness requires verification before returning it.
This is an execution-flow change, beyond adding verification instructions to the
system prompt.

## Verification inputs and output

Inputs:

- Original question and its source, scope, unit, rounding, and format requirements.
- Candidate answer.
- Available conversation and tool evidence.

The verifier must not receive the benchmark reference answer, annotator solution,
or evaluation scores. Runtime verification is separate from offline grading.

Example structured verdict:

```json
{
  "passed": false,
  "issues": [
    "The question requests thousand hours; the final answer is expressed in hours."
  ]
}
```

Feedback should identify concrete unmet requirements or evidence gaps. It should
allow the agent to correct its answer or make targeted tool calls when necessary.
The revised candidate is verified again.

## Harness responsibilities

- Preserve the candidate answer and the verdict in the execution history.
- On failure, append clearly identified verifier feedback and resume the loop.
- On success, return the verified candidate.
- Bound revision attempts and retain the existing limits on agent execution.
- Handle verifier errors and invalid verdicts explicitly; an error is not a pass.
- Record candidate/revision relationships, verdicts, latency, and any additional
  tool or model calls so the workflow can be inspected.

The implementation verifies the first candidate, permits one revision by default,
and verifies that revision. An unresolved rejection returns an error with the
candidates and verdicts preserved. Verifier errors and invalid JSON/schema
responses also return errors, never a successful unverified answer.

Agent turns retain the existing overall iteration limit, including revisions.
Verifier calls are additional, bounded by the revision limit plus one. If a
candidate uses the last agent turn and is rejected, no revision is possible.
Feedback is represented as a labeled user message in the agent context.
Evaluation agents now inject `LLMVerifier` with an independent OpenAI `gpt-5`
client by default. It uses `OPENAI_API_KEY` and a strict verdict JSON schema.
`VERIFIER_MODEL` and
`VERIFIER_PROVIDER`, CLI overrides, or explicit factory settings select its
model and provider. Earlier experiments below used the answering model for both
roles. The abstract `Verifier` interface permits an alternative implementation.
The verifier has no tools and sees no evaluator-only reference data.

## Limits and evaluation

### OpenAI GPT-5 verifier

Added `OpenAIModelClient` using the OpenAI Chat Completions API, with text/tool
history translation, function-call responses, refusal and output-limit handling,
SDK retries, cancellation propagation, and managed client cleanup. The default
verifier is now `gpt-5` with provider `openai` and `OPENAI_API_KEY`. Its default
8192-token completion budget includes reasoning. The answering model is unchanged.

Verifier requests supply a strict JSON schema for `passed` and `issues`; the
runtime still checks verdict consistency. Configuration retains explicit Hugging
Face verifier support when a different provider is selected.

Replayed saved Moon trial 2 (`17000`) and trial 3 (`17`) with the same runtime
evidence, without references or grading data. GPT-5 returned valid JSON for both:
it rejected trial 2 citing an inconsistent pace and the specified-source mismatch,
and accepted trial 3. Its rejection did not explicitly identify the final unit
error. This is a two-candidate smoke test, not an end-to-end correction trial or
an accuracy benchmark. Reports are saved at `.runs/openai-verifier-smoke.json`
and `.runs/openai-verifier-raw.json`.

Validation: all 42 targeted tests and Ruff pass. Full discovery ran 115 tests:
113 passed, with the same two existing output-limit failures described below.

### Larger verifier configuration and smoke test

The earlier larger-model configuration defaulted to a separate
`Qwen/Qwen3-235B-A22B-Instruct-2507` verifier, with independent model, provider,
and output limit settings. The answering model remains unchanged. CLI reports
record both model selections, and both clients are closed on completion or error.
All 31 targeted configuration, factory, CLI, verifier, and report tests pass;
Ruff passes.

Replayed the saved Moon trials 2 (`17000`) and 3 (`17`) from the five-trial run
through the larger verifier, supplying only their question, candidate, and runtime
evidence. Qwen accepted `17000`. For the correct candidate, it returned an invalid
JSON response with a trailing backtick; the harness returned a verification error.
The same outcomes occurred on a diagnostic replay that captured raw responses.
These checks do not demonstrate improved verification from increasing model size.
Saved diagnostic files: `.runs/large-verifier-smoke.json` and
`.runs/large-verifier-raw.json`. These are candidate replays, not fresh agent runs.

### 2026-12-01: four previously failing tasks

Reran the exact task rows saved in
`20261201T151923365323Z-02d463a0e99743fb93738f09b8207ee0`, using
`google/gemma-4-31B-it`, provider `auto`, math and cached web search, 10 agent
turns, 2048 output tokens, and one permitted revision. Runtime verification
used the same model client; only offline grading saw references.

The initial attempt produced three invalid-JSON verification errors and one
wrong answer. A diagnostic replay showed that Gemma sometimes wraps its verdict
in a Markdown JSON fence. The parser now accepts a single surrounding fence,
while retaining exact schema and consistency checks and rejecting extra prose.

After that fix, all four tasks completed without errors:

| Task | Accepted answer | Answer Match |
| --- | --- | --- |
| Moon marathon | `17` | Pass |
| Ping-pong | `100` | Fail; reference `3` |
| Paper author | `A New Software Agent 'Learning' Algorithm` | Fail |
| Doctor Who | `INT. CASTLE STAIRS - NIGHT` | Fail; reference `THE CASTLE` |

The verifier passed every first candidate, including all three incorrect answers.
No revisions occurred. Accuracy was **1/4**, matching the preceding four-task
run without a separate verifier. Total agent execution time, including verifier
calls, was about 89 seconds. This single selected run does not establish general
effectiveness; in particular, the passing marathon answer was already correct
before verification.

Saved [results](../.runs/evals/20261201T155356743269Z-f46c92cd43c546609871a7a3a57ecf5f/results.json)
and [traces](../.runs/evals/20261201T155356743269Z-f46c92cd43c546609871a7a3a57ecf5f/traces.json).
The initial attempt is preserved in
`20261201T155144689141Z-349241ca32f64550bdcdd96028677670`.

Validation: all 22 targeted verifier, factory, CLI, and report tests pass; Ruff
passes. The full 98-test suite run before the parser fix had two existing
output-limit failures: missing `ModelResponse.usage` and missing partial response
history. Those tests and the underlying output-limit behavior were outside this
verifier change.

The harness can enforce that verification runs. An LLM verifier can still miss
errors, falsely reject correct answers, or cause a correct candidate to regress.
The comparison to running unit tests describes the required gate in the workflow;
it does not make the verifier's judgment deterministic or authoritative.

Compare the current loop against the verification workflow on fixed task IDs and
settings, repeat trials, and include previously successful and unseen tasks.
Measure final accuracy, false accepts/rejects, correction/regression rates,
revision counts, tool calls, duration, and model cost when available.

Related notes:

- [Marathon trace analysis](level-1-first-problem-analysis.md).
- Trace readability: model turns and paired tool calls/results still need a clearer
  presentation. Verification records now link to candidate event IDs and retain
  timing and verdicts separately from conversation events.
