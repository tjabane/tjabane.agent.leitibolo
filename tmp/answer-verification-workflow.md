# Design note: verify candidate answers before returning them

Status: proposed experiment; not implemented.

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

Suggested initial experiment: verify the first candidate, allow at most one
revision, and verify the revised candidate. The policy for an unresolved failure
at that limit still needs to be decided. It must not silently label an unverified
answer as verified.

Other implementation details remain open: how verification consumes the overall
budget, how feedback is represented in model messages, and which model performs
verification. No separate agent or tool permissions are implied by this note.

## Limits and evaluation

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
- Trace readability: make model turns, calls, paired results, candidates, verdicts,
  and revisions easy to follow. This concern is recorded only; no trace-format
  changes are part of this note.
