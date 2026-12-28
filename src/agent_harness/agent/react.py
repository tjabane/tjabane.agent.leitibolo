"""Reusable ReAct model-to-tool execution loop implementing the Agent interface."""

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Sequence
from contextvars import Token
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from agent_harness.agent.base import Agent, AgentResult
from agent_harness.core.context import ACTIVE_CALL, Context, Event
from agent_harness.core.messages import ModelMessage, ToolCall, ToolResult, UserMessage
from agent_harness.hooks import AgentHook, HookContext, HookRunner
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, StopReason
from agent_harness.llm.types import ModelResponse
from agent_harness.sessions import Session, SessionStore
from agent_harness.tools.base import Tool

_ATTACHMENT_READER_TOOLS: frozenset[str] = frozenset({"media_reader"})
_RAW_TOOL_CALL_RE: re.Pattern[str] = re.compile(r"^\s*call:[A-Za-z_][A-Za-z0-9_]*\{")


@runtime_checkable
class _StatefulSession(Protocol):
    """Minimal protocol for a stateful sandbox session attached to a tool."""

    stateful: bool

    def stage_file(self, path: Path) -> str: ...

    def close(self) -> None: ...


def compose_react_instructions(instructions: str, max_iterations: int) -> str:
    """Append turn-budget and verification guidance to base instructions.

    Args:
        instructions: Base system instructions.
        max_iterations: Maximum model turns allowed for each task.

    Returns:
        Full system instructions used on normal turns.
    """
    return (
        f"{instructions}\n\nYou have at most {max_iterations} model turns "
        "for this task, including your final answer. A model turn may "
        "request multiple tool calls.\n\n"
        "Before submitting your final answer, verify the proposed solution "
        "against the original question. Confirm that the evidence satisfies "
        "any specified source requirements, the calculation is consistent, "
        "and the final answer uses the requested units, rounding, and scope. "
        "If a requirement remains unresolved, address that specific gap. "
        "If all requirements are satisfied, submit the answer using the "
        "results already available."
    )


class ReActAgent(Agent):
    """Base ReAct agent that alternates between model reasoning and tool calls."""

    def __init__(
        self,
        instructions: str,
        model_client: ModelClient,
        tools: Sequence[Tool],
        max_iterations: int = 10,
        *,
        empty_response_retries: int = 0,
        session_store: SessionStore | None = None,
        hooks: Sequence[AgentHook] = (),
    ) -> None:
        """Configure the ReAct loop, tools, turn budget, and retry limits.

        Args:
            instructions: Base instructions for each task.
            model_client: Injected client used to generate model responses.
            tools: Tools available throughout the execution loop.
            max_iterations: Maximum model turns per task.
            empty_response_retries: Bounded retries when a COMPLETED response
                contains no model message.
            session_store: Optional async store used to load and save
                conversation history when ``session_id`` is passed to ``run()``.
            hooks: Optional lifecycle hooks executed around run, model, and
                tool boundaries in onion order.

        Raises:
            ValueError: If ``max_iterations`` is not positive or
                ``empty_response_retries`` is negative.
        """
        if type(max_iterations) is not int or max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer.")
        if type(empty_response_retries) is not int or empty_response_retries < 0:
            raise ValueError("empty_response_retries must be a nonnegative integer.")
        self.model_client: ModelClient = model_client
        self.tools: list[Tool] = list(tools)
        self.max_iterations: int = max_iterations
        self.empty_response_retries: int = empty_response_retries
        self.session_store: SessionStore | None = session_store
        self.hooks: tuple[AgentHook, ...] = tuple(hooks)
        self._hook_runner: HookRunner = HookRunner(self.hooks)
        self._instructions: str = self._compose_instructions(
            instructions=instructions,
            max_iterations=max_iterations,
        )

    @property
    def instructions(self) -> str:
        """Return the effective system instructions for this agent."""
        return self._instructions

    def _compose_instructions(self, instructions: str, max_iterations: int) -> str:
        """Append turn-budget and verification guidance to base instructions.

        Args:
            instructions: Base system instructions.
            max_iterations: Maximum model turns allowed for each task.

        Returns:
            Full system instructions used on normal turns.
        """
        return compose_react_instructions(instructions, max_iterations)

    def _final_turn_instructions(self, instructions: str) -> str:
        """Build instructions for the final turn when tools are disabled.

        Args:
            instructions: Effective instructions from normal turns.

        Returns:
            Instructions telling the model that tools are disabled and
            requesting a final answer from available evidence.
        """
        return (
            f"{instructions}\n\nThis is your final model turn and tools are "
            "disabled for this turn. Do not emit tool calls or raw tool JSON. "
            "Return your best supported final answer now using the evidence "
            "already available. If the evidence is insufficient, state that "
            "limitation."
        )

    def _build_request(
        self,
        context: Context,
        *,
        iteration: int,
        is_final_turn: bool,
    ) -> ModelRequest:
        """Build the model request for one turn of the loop.

        Args:
            context: Active run context containing recorded events.
            iteration: Zero-based turn index.
            is_final_turn: Whether this is the last allowed turn.

        Returns:
            ``ModelRequest`` with top-level messages, tools, and ``tool_choice``.
        """
        del iteration
        instructions: str = (
            self._final_turn_instructions(self._instructions)
            if is_final_turn
            else self._instructions
        )
        tool_choice: Literal["auto", "none"] = "none" if is_final_turn else "auto"
        return ModelRequest(
            instructions=instructions,
            messages=[
                event.message
                for event in context.events
                if event.parent_call_id is None
            ],
            tools=[tool.definition for tool in self.tools],
            tool_choice=tool_choice,
        )

    def _find_stateful_session(self) -> _StatefulSession | None:
        """Return the first stateful sandbox session owned by any tool, if any."""
        tool: Tool
        for tool in self.tools:
            session: object = getattr(tool, "session", None)
            if isinstance(session, _StatefulSession) and session.stateful:
                return session
        return None

    async def _prepare_run(
        self,
        query: str,
        attachments: Sequence[Path],
    ) -> str:
        """Reset per-run tool state and prepare any local attachments.

        Args:
            query: Raw user task prompt.
            attachments: Local file paths attached to this task.

        Returns:
            Query augmented with staged sandbox paths or local attachment
            metadata.

        Raises:
            FileNotFoundError: If an attachment path does not exist.
            RuntimeError: If attachments are provided without a sandbox or
                attachment reader tool.
        """
        tool: Tool
        for tool in self.tools:
            reset: object = getattr(tool, "reset", None)
            if callable(reset):
                reset()

        if not attachments:
            return query

        session: _StatefulSession | None = self._find_stateful_session()
        if session is None:
            has_reader: bool = any(
                tool.definition.name in _ATTACHMENT_READER_TOOLS for tool in self.tools
            )
            if not has_reader:
                raise RuntimeError(
                    "Attachments require a stateful sandbox or media reader tool."
                )

        prepared: str = query
        path: Path
        for path in attachments:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Download the attachment and set file_path to its local path: "
                    f"{path}"
                )
            if session is not None:
                remote: str = await asyncio.to_thread(session.stage_file, path)
                prepared += f"\n\nAttached file in the Python sandbox: {remote}"
            else:
                attachment_meta: str = json.dumps(
                    {
                        "file_name": path.name,
                        "file_path": str(path.resolve()),
                    },
                    ensure_ascii=False,
                )
                hint: str = (
                    "\nUse the appropriate attachment tool to inspect this file."
                )
                prepared += "\n\nAttached file (local path): " + attachment_meta + hint
        return prepared

    async def _cleanup_run(self) -> None:
        """Release per-task stateful sandbox resources after a run finishes."""
        session: _StatefulSession | None = self._find_stateful_session()
        if session is not None:
            await asyncio.to_thread(session.close)

    @staticmethod
    def _has_dangling_tool_call(context: Context) -> bool:
        """Return whether the last top-level event is an unanswered ``ToolCall``.

        Args:
            context: Active run context to inspect.

        Returns:
            ``True`` if persisting ``context`` would leave an unpaired tool call.
        """
        event: Event
        for event in reversed(context.events):
            if event.parent_call_id is None:
                return isinstance(event.message, ToolCall)
        return False

    async def run(
        self,
        query: str,
        *,
        attachments: Sequence[Path] = (),
        session_id: str | None = None,
    ) -> AgentResult:
        """Run the ReAct model-to-tool loop for one task turn.

        Args:
            query: User prompt or task specification.
            attachments: Optional local file paths attached to this task.
            session_id: Optional session identifier used to load and persist
                conversation history via ``self.session_store``.

        Returns:
            ``AgentResult`` with the final outcome and recorded ``Context``.

        Raises:
            ValueError: If ``session_id`` is provided without a configured
                ``session_store``.
        """
        if session_id is not None and self.session_store is None:
            raise ValueError("session_id requires a configured session_store.")

        session: Session | None = None
        context: Context | None = None
        hook_context: HookContext | None = None
        agent_result: AgentResult | None = None
        initial_event_count: int = 0
        try:
            prepared_query: str = await self._prepare_run(query, attachments)
            if session_id is not None and self.session_store is not None:
                session = await self.session_store.get_or_create(session_id)
                context = Context(events=session.events)
            else:
                context = Context()
            initial_event_count = len(context.events)
            context.add_event(message=UserMessage(content=prepared_query))
            hook_context = HookContext(
                context=context,
                query=prepared_query,
                session_id=session_id,
            )
            await self._hook_runner.run_before_run(hook_context)
            retries_used: int = 0
            iteration: int
            for iteration in range(self.max_iterations):
                hook_context.iteration = iteration
                is_final_turn: bool = iteration == self.max_iterations - 1
                retry_hint: str | None = None
                while True:
                    request: ModelRequest = self._build_request(
                        context,
                        iteration=iteration,
                        is_final_turn=is_final_turn,
                    )
                    if retry_hint is not None:
                        request.instructions = f"{request.instructions}\n\n{retry_hint}"
                        request.messages = [
                            *request.messages,
                            UserMessage(content=retry_hint),
                        ]
                    request = await self._hook_runner.run_before_model(
                        hook_context, request
                    )
                    model_result: Result[
                        ModelResponse, str
                    ] = await self.model_client.generate(request)
                    model_result = await self._hook_runner.run_after_model(
                        hook_context, model_result
                    )
                    if isinstance(model_result, Err):
                        if (
                            "JSONDecodeError" in model_result.error
                            and retries_used < self.empty_response_retries
                        ):
                            retries_used += 1
                            retry_hint = (
                                "Your previous tool call contained malformed JSON "
                                "arguments. Ensure every tool call uses valid JSON "
                                "or provide your final answer."
                            )
                            continue
                        agent_result = AgentResult(
                            result=model_result, context=context
                        )
                        return agent_result

                    response: ModelResponse = model_result.value
                    if response.stop_reason in (
                        StopReason.COMPLETED,
                        StopReason.STOP_SEQUENCE,
                    ):
                        model_message: ModelMessage | None = next(
                            (
                                msg
                                for msg in response.messages
                                if isinstance(msg, ModelMessage)
                            ),
                            None,
                        )
                        if model_message is not None:
                            if (
                                is_final_turn
                                and _RAW_TOOL_CALL_RE.match(model_message.content)
                                and retries_used < self.empty_response_retries
                            ):
                                retries_used += 1
                                retry_hint = (
                                    "Your previous response emitted a raw tool call "
                                    "instead of a final answer. Tools are disabled "
                                    "on this turn. Output only your final answer now."
                                )
                                continue
                            if (
                                response.stop_reason == StopReason.COMPLETED
                                and not model_message.content.strip()
                                and retries_used < self.empty_response_retries
                            ):
                                retries_used += 1
                                retry_hint = (
                                    "Your previous response was empty. Provide a "
                                    "complete response or your final answer now."
                                )
                                continue
                            context.add_event(model_message)
                            agent_result = AgentResult(
                                result=Ok(value=model_message.content), context=context
                            )
                            return agent_result
                        if (
                            response.stop_reason == StopReason.COMPLETED
                            and retries_used < self.empty_response_retries
                        ):
                            retries_used += 1
                            retry_hint = (
                                "Your previous response was empty. Provide a "
                                "complete response or your final answer now."
                            )
                            continue
                    elif response.stop_reason == StopReason.TOOL_CALL:
                        tool_calls: list[ToolCall] = [
                            message
                            for message in response.messages
                            if isinstance(message, ToolCall)
                        ]
                        if tool_calls:
                            context.add_events(messages=tool_calls)
                            tool_results: list[
                                ToolResult
                            ] = await self._execute_tool_calls(
                                tool_calls, context, hook_context
                            )
                            context.add_events(messages=tool_results)
                            break
                    elif response.stop_reason == StopReason.OUTPUT_LIMIT:
                        context.add_events(
                            message
                            for message in response.messages
                            if isinstance(message, ModelMessage)
                        )

                    agent_result = AgentResult(
                        result=Err(error=response.stop_reason.error_message),
                        context=context,
                    )
                    return agent_result
            agent_result = AgentResult(
                result=Err(error="Max iterations reached without a final result."),
                context=context,
            )
            return agent_result
        finally:
            if hook_context is not None and agent_result is not None:
                await self._hook_runner.run_after_run(hook_context, agent_result)
            if (
                session is not None
                and self.session_store is not None
                and context is not None
                and len(context.events) > initial_event_count + 1
                and not self._has_dangling_tool_call(context)
            ):
                session.events = list(context.events)
                session.updated_at = datetime.now(UTC)
                await self.session_store.save(session)
            await self._cleanup_run()

    async def _execute_tool_calls(
        self,
        tool_calls: list[ToolCall],
        context: Context | None = None,
        hook_context: HookContext | None = None,
    ) -> list[ToolResult]:
        """Execute a turn's tool calls sequentially with fault isolation.

        Args:
            tool_calls: Tool calls requested by the model in one turn.
            context: Active run context for propagating ``ACTIVE_CALL``.
            hook_context: Optional per-run hook context for tool hooks.

        Returns:
            Matching ``ToolResult`` entries in call order.
        """
        tools_by_name: dict[str, Tool] = {
            tool.definition.name: tool for tool in self.tools
        }
        tool_results: list[ToolResult] = []
        tool_call: ToolCall
        for tool_call in tool_calls:
            active_call: ToolCall = tool_call
            short_circuit_result: ToolResult | None = None
            if hook_context is not None:
                decision: ToolCall | ToolResult = (
                    await self._hook_runner.run_before_tool_call(
                        hook_context, tool_call
                    )
                )
                if isinstance(decision, ToolResult):
                    short_circuit_result = decision
                else:
                    active_call = decision

            if short_circuit_result is not None:
                tool_result: ToolResult = short_circuit_result
            else:
                token: Token[tuple[Context, str] | None] = ACTIVE_CALL.set(
                    (context, active_call.call_id) if context else None
                )
                try:
                    tool: Tool | None = tools_by_name.get(active_call.name)
                    if tool is None:
                        raise ValueError(f"Unknown tool: {active_call.name}")
                    output: str | Awaitable[str]
                    if inspect.iscoroutinefunction(tool.execute):
                        output = tool.execute(**active_call.arguments)
                    else:
                        execution: asyncio.Task[Any] = asyncio.create_task(
                            asyncio.to_thread(tool.execute, **active_call.arguments)
                        )
                        try:
                            output = await asyncio.shield(execution)
                        except asyncio.CancelledError:
                            # Threads cannot be cancelled. Finish this bounded
                            # tool call before the worker closes, then preserve
                            # cancellation.
                            await asyncio.gather(execution, return_exceptions=True)
                            raise
                    content: str = (
                        await output if inspect.isawaitable(output) else output
                    )
                    tool_result = ToolResult(
                        call_id=active_call.call_id, outcome=Ok(value=content)
                    )
                except Exception as error:
                    tool_result = ToolResult(
                        call_id=active_call.call_id,
                        outcome=Err(error=f"{type(error).__name__}: {error}"),
                    )
                finally:
                    ACTIVE_CALL.reset(token)

            if hook_context is not None:
                tool_result = await self._hook_runner.run_after_tool_call(
                    hook_context, active_call, tool_result
                )
            tool_results.append(tool_result)
        return tool_results
