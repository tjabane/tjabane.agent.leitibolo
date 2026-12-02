# Harness performance experiments

Date: 2026-12-02 (Africa/Johannesburg)

## Research question

How much can the harness improve the performance of a fixed model without
training or changing its weights?

Most work so far has expanded the agent's available capabilities. The next step
is to investigate how effectively it uses those capabilities, while also exploring
new action interfaces that could support better reasoning and verification.
Continue with GAIA for an initial controlled experiment before deciding whether
to move to a minimal SWE agent with Gemma. There is no need to abandon GAIA.

## Observations from the existing runs

- Some tasks exhausted the iteration budget without producing a final answer.
- Some tasks made unnecessary, repeated, or ineffective tool calls.
- The final-turn policy requests an answer but still permits tool calls, leaving
  the model able to spend its last turn on an action it cannot follow up on.
- More iterations did not consistently resolve failures. The Level 1 increase
  from 10 to 20 iterations improved the observed score, but single-run variability
  prevents attributing the entire difference to the larger budget.
- Tool availability matters: exhausted search and inference credits impaired the
  later model comparison. The exact-request cache provided little cross-model reuse.

See the [evaluation log](../evals/RESULTS.md) for scores and recorded limitations.

## Experiment candidates

### Completion and recovery policies

Investigate disabling tools on the final turn, reserving budget for an answer,
and detecting repeated actions that produce no useful progress. Return explicit
failure feedback and encourage a change of approach. Distinguish retryable errors
from persistent conditions such as exhausted credits.

Measure whether these changes produce more correct completed tasks, rather than
merely turning runtime failures into incorrect answers.

### Code execution in a sandbox

Explore an isolated environment where the agent can write and execute code,
inspect results, and revise its approach. CodeAct is a candidate action interface.
This can introduce new possibilities for reasoning and verification through
parsing, enumeration, path traversal, calculations, and executable assertions.

Compare the current tools with code execution while keeping the model fixed.
Specify available libraries, persistent state, execution limits, and feedback.
Keep benchmark reference answers and grading artifacts outside the agent's
accessible environment.

### Higher thinking effort

Experiment with higher thinking effort where the selected model and provider
expose a supported control. Record the actual setting and how reasoning consumes
the completion budget. Keep this separate from changing the iteration limit.

Measure accuracy alongside token usage, cost, latency, and output-limit failures.
Higher effort is a hypothesis to test, not an assumed improvement.

### Planning tools and persistent task state

Explore a lightweight planning or todo tool that records requirements, next
actions, unresolved questions, and completed steps across turns. Let the agent
revise its plan when observations contradict its assumptions.

Test whether explicit state reduces omitted requirements, premature answers,
unnecessary calls, and repeated unsuccessful approaches. Check whether maintaining
the plan costs more than it helps on simple tasks.

## Evaluation approach

1. Inspect traces from a small development set and select one recurring failure.
2. Write a hypothesis connecting one harness change to that failure.
3. Compare the change with the unchanged baseline using working dependencies.
4. Hold the model, task selection, scorer, and relevant resource budgets fixed;
   document intentional differences. Equal turn counts can represent different
   amounts of work when comparing action interfaces.
5. Repeat runs where variability could affect the conclusion, and retain separate
   tasks that are not inspected while tuning.
6. Record accuracy, runtime and grading errors, tool failures, unnecessary calls,
   tokens, cost, and latency where available. Track both newly solved tasks and
   regressions on previously correct tasks.

The immediate aim is one interpretable harness-performance experiment, rather
than introducing every mechanism together. These notes record candidates; they
do not claim that the proposed mechanisms have already improved performance.

## Reading plan for 2026-12-03

Focus on evaluation first, then code execution. ReAct has already been read.
Preserve the preference to attempt an independent design before studying other
harness implementations. Leave ToT, surveys, and implementation comparisons for
subsequent days.

1. **AI Evals in Practice: Testing, Reliability, and Quality for LLM Systems in
   Production, by Caio Incau — 30–45 minutes.** Start with Chapter 2 on datasets,
   scorers, and runners, then skim Chapter 8 on agent trajectories, tool calls,
   and multi-turn evaluation. Use this as the first practical guide; keep
   *Evals for AI Engineers*, by Shreya Shankar and Hamel Husain, particularly
   Chapter 3 on error analysis, as a complementary reference.
   Write down what should remain constant when testing one harness change.
   Ask whether the evaluation can distinguish a model mistake from a harness
   failure, broken dependency, or scoring mistake.
   See the [chapter listing](https://www.oreilly.com/library/view/ai-evals-in/9781808817250/text/ch001.xhtml)
   and [publisher's preface](https://subscription.packtpub.com/book/business-and-other/9781808817250/pref/preflvl1sec01/preface).
2. **[Executable Code Actions Elicit Better LLM Agents (CodeAct)](https://proceedings.mlr.press/v235/wang24h.html)
   — 45–60 minutes.** Focus on the action-space comparison and experiments with
   existing models. Distinguish those results from the fine-tuning contribution.
   Ask what becomes possible when the same model can construct and execute a
   procedure. Leave the implementation unread for now.
3. **[Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798)
   — 20–30 minutes.** Focus on reconsidering an answer versus receiving external
   feedback. Interpret the findings within the tested models and settings, rather
   than as a universal verdict on self-critique.
4. **One failed evaluation trace — 15 minutes.** Write four sentences:
   - What failed?
   - What information or action was missing?
   - Which single harness change might help?
   - What result would provide evidence that it helped?

Target outcome: one testable experiment. A complete architecture is not required
at this stage.
