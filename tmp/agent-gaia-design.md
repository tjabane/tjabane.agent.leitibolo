# Temporary design: agent harness and GAIA evaluations

Working notes from our conversation. Names and signatures are provisional.
This records the design direction; details below are still open for discussion.

## Design direction

The agent owns the ReAct loop in `agent.py`. It uses a model client to communicate
with a model provider and tools to perform actions. We will start simply and
improve the design one step at a time.

The context holds an ordered history of events. These events are the ground truth
for a run. Model requests are built from that history rather than from a separate
conversation history that could drift from it.

The model client is an interface. Each provider has its own implementation behind
that interface. The agent passes a model request object to the client and receives
a model response object back.

## Overall flow

```mermaid
flowchart TD
    U[User input] --> C[Context: ordered event history]
    C --> P[Project relevant events into messages]
    D[Available tool definitions] --> R[ModelRequest]
    P --> R
    R --> I[ModelClient interface]
    I --> A[Provider implementation]
    A --> API[Provider API]
    API --> S[ModelResponse]
    S --> E[Record model response as events]
    E --> Q{Tool calls requested?}
    Q -->|Yes| T[Execute tools and record results]
    T --> C
    Q -->|No: final answer| F[Finish run]
```

## Tool definitions, calls, and results

Open design work: we still need to iron out the tools, their definitions, argument
schemas, and execution interface. The examples below illustrate the flow and do
not settle those contracts.

Tool definitions describe the available tools: their names, descriptions, and
argument schemas. They are supplied in the model request alongside projected
conversation messages.

The tool name selects the implementation. The call ID identifies one invocation.
The model/provider response supplies a call ID, and the harness preserves that ID
when recording and returning the result. Two invocations of the same tool have
different call IDs.

```mermaid
sequenceDiagram
    participant H as Harness
    participant C as ModelClient / provider
    participant T as Calculator

    H->>C: Request: history + calculator definition
    C-->>H: Tool call: call_1, calculator, expression 2+2
    Note over H: Append model response to event history
    H->>T: Execute calculator with expression 2+2
    T-->>H: Result: 4
    Note over H: Append ToolResult: call_id=call_1, content=4
    H->>C: Next request: history including call_1 and its result
    C-->>H: Final answer: 4
```

The result returns to the model in the next request. The projection includes both
the assistant's original tool call and the matching result. Each provider client
converts these common objects into its API's message format while preserving the
association.

Conceptual objects, with exact fields still open:

```python
ToolCall(
    call_id="call_1",
    name="calculator",
    arguments={"expression": "2+2"},
)

ToolResult(
    call_id="call_1",
    content="4",
)
```

```mermaid
flowchart LR
    D[Tool definition: calculator] -->|Selected by name| C1[ToolCall: call_1]
    D -->|Selected by name| C2[ToolCall: call_2]
    C1 -->|Matching call_id| R1[ToolResult: call_1]
    C2 -->|Matching call_id| R2[ToolResult: call_2]
    R1 --> P[Next model request]
    R2 --> P
```

## Responsibilities

## Runs and sessions

A run starts when the user sends one message. It includes the model calls, tool
execution, and events needed to handle that message, until the agent finishes,
fails, or reaches a limit. A run can contain multiple model/tool cycles.

A session groups the runs in a continuing conversation. The first user message
creates its first run; subsequent user messages create additional runs in the
same session. Later runs can use relevant history from earlier runs as context.

```mermaid
flowchart TD
    S[Session] --> R1[Run 1: first user message]
    S --> R2[Run 2: next user message]
    S --> R3[Run 3: next user message]
    R1 --> E1[Model and tool events for run 1]
    R2 --> E2[Model and tool events for run 2]
    R3 --> E3[Model and tool events for run 3]
    E1 -. Prior history .-> R2
    E2 -. Prior history .-> R3
```

Session persistence must preserve event order and run boundaries. The exact
representation of session IDs, run IDs, and historical context remains open.

## Type organization

Current type organization:

```text
agent/
    agent.py       # Agent and ReAct loop
    context.py     # Context and Event
    messages.py    # UserMessage, ModelMessage, ToolCall, ToolResult
llm/
    client.py      # Async ModelClient abstract interface
    types.py       # ModelRequest and ModelResponse
sessions/
    store.py       # Session persistence (still to be implemented)
```

`Context` currently holds a list of events. `ModelResponse` contains model messages
and tool calls plus a required `StopReason`: completed, tool_call, output_limit,
stop_sequence, refusal, content_filter, or unknown. Provider clients must normalize
their response metadata and output items to these outcomes. A completed provider
response containing tool calls must be classified as tool_call, unless it was
truncated or otherwise interrupted. Unknown outcomes must not be assumed complete.
Usage fields remain to be designed. Network/API failures raise exceptions rather
than being represented as successful generation outcomes.
`Event` has moved out of session storage into the context module. Additional
scaffold cleanup is a separate next step.

### Agent

- Runs the ReAct cycle.
- Uses the context to determine the next step.
- Calls the model client with a request object.
- Coordinates tool execution and stopping decisions.

### Context and events

Implemented foundation: each `Context` generates and owns one run ID.
`Context.add_event(message)` creates and appends an `Event` with that run ID,
a typed message, its own event ID, and a UTC timestamp. Events have no arbitrary
metadata field. Context exposes the run ID through a read-only property and
events as a tuple snapshot; new events are added through `add_event()`.
`Event` is a frozen dataclass. This protection is shallow: contained messages
are still mutable. Message types have fixed string discriminators. The
initial `ModelRequest` contains instructions, projected messages, and tools.
Tool definitions use a provisional dictionary shape pending further design.

```python
request = ModelRequest(
    instructions=instructions,
    messages=[event.message for event in events],
    tools=tool_definitions,
)
```

This is the simplest projection for the currently supported message events;
selection, compaction, and additional lifecycle events remain future work.

- Holds the ordered events for the current run.
- Includes user messages, model messages, tool calls, and tool results.
- Provides the source material for constructing model requests.
- Provides execution evidence for evaluations and debugging.

The history can contain more information than we send to the model. Execution
timing, for example, may help evals without appearing in model messages. Selecting
or compacting information for a request should preserve the original events as
the record of what happened.

### ModelRequest

Represents the input to one model generation. Candidate contents are messages
derived from events, available tool definitions, and generation settings. The
exact fields and responsibility for building this object remain open.

### ModelClient

Defines the common contract between the agent and providers. Conceptually:

```python
async def generate(request: ModelRequest) -> ModelResponse: ...
```

Each provider implements this operation and translates between the common objects
and its own API formats. Candidate implementation names include
`OpenAIModelClient` and `AnthropicModelClient`. The interface is implemented as an
abstract base class (`ABC`) with an async `generate()` method. Callers await the
response. Provider and model selection remain open.

### ModelResponse

Represents the result of one generation. Candidate contents are assistant text,
requested tool calls, token usage, and a stop reason. Provider continuation data
may also need to survive subsequent turns; its representation remains open.

## Event example and an unresolved distinction

A possible history is:

```text
UserMessage
ModelMessage requesting a tool
ToolCall
ToolResult
ModelMessage with a final answer
```

We still need to decide how model-requested tool calls relate to execution events.
One proposal is that the model message records the request, while a tool-call
event records an execution attempt. This distinguishes a requested action from an
action that actually ran, including requests rejected before execution. Avoid
storing the same fact twice without a clear relationship.

Tool-call IDs should connect requests, execution attempts, and results. We still
need to define event fields, ordering, errors, and additional lifecycle events.

## Ownership proposals to discuss

- The agent or harness appends events; provider clients return responses without
  mutating the context directly.
- Begin with an in-memory event list and add persistence when needed.
- Derive model requests and evaluation metrics from the same event history.
- Keep context local to a run so unrelated tasks do not share history.

These are proposals, not settled implementation details.

## GAIA evaluation connection

Our first development task is the marathon question in the public
`2023_level1` validation split:

```text
e1fc63a2-da7a-432f-be78-7c4a95598703
```

The eval loads the task, passes its question to the agent, and compares the final
answer with the reference afterward. The reference stays outside the agent context
and model requests. Attachment support will be needed for other tasks.

The event history can provide tool-call counts, model-call counts, errors,
duration, and token usage where available. These diagnostic metrics remain
separate from answer correctness. Each count needs a precise definition,
especially requested versus attempted tool calls.

The existing simple eval expects `Agent.run(question)` to return a string.
How it will access the context, events, and final status is still open. We have
not committed to replacing that return value with a result object.

## Details to iron out

1. Context fields and event types and payloads.
2. Requested tool calls versus actual execution events.
3. Who appends events and how their order is maintained.
4. Who builds `ModelRequest`, and which events become model-visible messages.
5. The fields of `ModelRequest` and `ModelResponse`.
6. Async integration with the agent and evaluation runner.
7. Provider continuation data and unsupported capabilities.
8. Agent inputs, return value, and how evals read events.
9. Errors, limits, and completion status.
10. The first provider and tools.
