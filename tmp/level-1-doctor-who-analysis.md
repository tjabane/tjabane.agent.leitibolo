# Temporary analysis: Level 1, task 7 - Doctor Who script location

## Finding

The agent found the relevant official-script snippet, including the opening
scene heading, but returned the entire heading instead of its location component.

```text
Agent answer: INT. THE CASTLE - DAY
Reference:    THE CASTLE
```

This is primarily an answer-scope mismatch. The setting is identified correctly,
but the final field includes an interior marker and time of day. The wording
"exactly as it appears in the first scene heading" plausibly encouraged copying
the full heading, while the question asks what the location is called.

## Evidence and scope

- Task ID: `4b6bb5f7-f634-410e-815d-e673ab7f8632`.
- Run: `20261201T125406854130Z-26a1a68803664667ae7a713c6634fe44`.
- Context: `b3ed0e16-7b59-4cee-b691-f4b812b5f2c6`.
- Model: `google/gemma-4-31B-it`; limit: 10 model turns.
- Duration: **9.433 seconds**; 8 events; 3 successful web searches.
- No agent execution error.

Sources: saved [results](../.runs/evals/20261201T125406854130Z-26a1a68803664667ae7a713c6634fe44/results.json)
and [traces](../.runs/evals/20261201T125406854130Z-26a1a68803664667ae7a713c6634fe44/traces.json).
This analysis uses the saved search snippets, not a new download or independent
inspection of the PDF. No live semantic grader or fresh agent run was used.

## Recorded sequence

Event numbers refer to the saved event array. Offsets are event-recording times
relative to the user event, not measured tool execution durations.

| Events | Offset, call to result | Search | Relevant evidence |
| --- | --- | --- | --- |
| 1 | 0.000 s | User question. | Requests the setting's name from the first scene heading of the official script. |
| 2 -> 3 | 0.734 -> 2.454 s | `Doctor Who Series 9 Episode 11 script maze location scene heading` | Finds the BBC script PDF, but the returned excerpt concerns a later passage, not the opening heading. |
| 4 -> 5 | 3.425 -> 4.991 s | `"Heaven Sent" script first scene heading location` | Mostly irrelevant snippets, including Instagram and a generic PDF-search page. |
| 6 -> 7 | 6.291 -> 7.876 s | `"Heaven Sent" Steven Moffat script "INT." first scene heading` | BBC result exposes the opening heading: `INT. THE CASTLE - DAY`. |
| 8 | 9.429 s | Final response. | Copies `INT. THE CASTLE - DAY` as the final answer. |

Call IDs, in order:

1. `chatcmpl-tool-8fb15689aecdc30e`.
2. `chatcmpl-tool-8bf78e4b1549f023`.
3. `chatcmpl-tool-b5c485aa21ac0b22`.

The pattern is consistent with three tool-request turns followed by a final
response. The run did not reach the forced final turn.

## Where the answer diverges

The saved BBC snippet identifies the episode and writer, then gives:

```text
INT. THE CASTLE - DAY
```

Its source URL in the trace is:
`https://www.bbc.co.uk/writers/documents/doctor-who-s9-ep11-heaven-sent-steven-moffat.pdf`.

The three heading components are:

| Component | Text | Requested location name? |
| --- | --- | --- |
| Interior/exterior marker | `INT.` | No |
| Location | `THE CASTLE` | Yes |
| Time of day | `DAY` | No |

The final response introduces its answer as the first scene heading identifying
the location, which is consistent with answering a broader question than the
requested location name. It does not invent a different setting.

There is no evidence that a tool failed. Nor does this look like a failure to find
the source: the decisive snippet was available before finalization.

## Retrieval quality and limits

The first query found an official source but not the required portion. The second
query returned low-value results; matching the query words in a page title did
not establish that the content answered the question. The third query recovered
useful evidence from the BBC source.

Three searches were not exact duplicates: the later query changed the retrieved
passage. This differs from the repeated calculator conversions in task 1.
Fetching the discovered PDF and reading its opening page could be an alternative,
but the agent currently has no dedicated full-document retrieval tool.

The PDF is a web resource discovered during the task, not a dataset attachment.
Selecting tasks without attachments does not remove such document-reading needs.

## Grading interpretation

- Current deterministic answer matching still fails. Removing case and whitespace
  leaves extra `INT.` and `- DAY` text.
- A semantic rubric could accept identification of the setting while a separate
  answer-scope check records the unnecessary heading components. No judge verdict
  has been obtained for this analysis.
- A global substring matcher would be too permissive: a response could mention
  the reference while also giving a contradictory answer. Any field extraction
  should be justified by task type, not added as a universal normalization rule.

## Proposed follow-up experiments and notes

1. Test a general finalization instruction to return the requested entity or field
   while preserving its spelling, rather than copying surrounding source text.
2. Keep source-grounded answer correctness separate from compliance with the
   requested answer scope.
3. Consider direct document retrieval for already-discovered official sources.
4. Note the raw trace's readability problem: model turns should be identifiable,
   and each call should be paired with its result. No trace reformatting is made
   here, consistent with the request to record this concern only.
5. Dedicated per-call timing remains needed; event timestamps alone are not
   reliable tool-latency measurements.

No agent, grader, prompt, or trace-format changes were made for this analysis.
