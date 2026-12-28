"""Lifecycle hook contracts and onion-ordered hook runner."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_harness.agent.base import AgentResult
from agent_harness.core.context import Context
from agent_harness.core.messages import ToolCall, ToolResult
from agent_harness.library.result import Result
from agent_harness.llm.types import ModelRequest, ModelResponse


@dataclass
class HookContext:
    """Mutable per-run context shared across all lifecycle hooks.

    Attributes:
        context: Active run ``Context`` holding recorded events.
        query: Prepared user prompt for this run.
        session_id: Optional session identifier for this run.
        iteration: Zero-based model iteration index currently executing.
        state: Per-run scratchpad dictionary for passing data between hooks
            (for example, from ``before_run`` to ``after_run``).
    """

    context: Context
    query: str
    session_id: str | None = None
    iteration: int = 0
    state: dict[str, Any] = field(default_factory=dict)


class AgentHook:
    """Base class for async agent lifecycle hooks with no-op defaults.

    Subclass ``AgentHook`` and override only the lifecycle methods you need.
    Returning ``None`` from a transform hook leaves the current value unchanged.
    """

    async def before_run(self, hook_context: HookContext) -> None:
        """Run once before the agent's model-to-tool loop begins.

        Args:
            hook_context: Shared per-run hook context.
        """
        return None

    async def before_model(
        self,
        hook_context: HookContext,
        request: ModelRequest,
    ) -> ModelRequest | None:
        """Run before each ``model_client.generate()`` call.

        Args:
            hook_context: Shared per-run hook context.
            request: Outgoing model request.

        Returns:
            Replacement ``ModelRequest``, or ``None`` to keep ``request`` as-is.
        """
        del hook_context, request
        return None

    async def after_model(
        self,
        hook_context: HookContext,
        result: Result[ModelResponse, str],
    ) -> Result[ModelResponse, str] | None:
        """Run after each ``model_client.generate()`` call.

        Args:
            hook_context: Shared per-run hook context.
            result: ``Ok(ModelResponse)`` or ``Err(error)`` returned by the client.

        Returns:
            Replacement result, or ``None`` to keep ``result`` as-is.
        """
        del hook_context, result
        return None

    async def before_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
    ) -> ToolCall | ToolResult | None:
        """Run before executing a single ``ToolCall``.

        Args:
            hook_context: Shared per-run hook context.
            tool_call: Tool invocation requested by the model.

        Returns:
            - ``None`` to execute ``tool_call`` unchanged.
            - A replacement ``ToolCall`` to rewrite arguments or tool name.
            - A ``ToolResult`` to short-circuit and skip executing the tool.
        """
        del hook_context, tool_call
        return None

    async def after_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
        tool_result: ToolResult,
    ) -> ToolResult | None:
        """Run after a tool call completes (or is short-circuited).

        Args:
            hook_context: Shared per-run hook context.
            tool_call: Tool invocation that was executed or blocked.
            tool_result: Resulting ``ToolResult``.

        Returns:
            Replacement ``ToolResult``, or ``None`` to keep ``tool_result`` as-is.
        """
        del hook_context, tool_call, tool_result
        return None

    async def after_run(
        self,
        hook_context: HookContext,
        result: AgentResult,
    ) -> None:
        """Run once after the agent's execution loop produces an ``AgentResult``.

        Args:
            hook_context: Shared per-run hook context.
            result: Final ``AgentResult`` for this run.
        """
        del hook_context, result
        return None


class HookRunner:
    """Execute registered ``AgentHook`` instances in onion (middleware) order.

    ``before_*`` hooks execute in registration order (``[h1, h2, ...]``) and
    ``after_*`` hooks execute in reverse order (``[..., h2, h1]``).
    """

    def __init__(self, hooks: Sequence[AgentHook] = ()) -> None:
        """Store an immutable tuple of hooks to execute.

        Args:
            hooks: Ordered lifecycle hooks.
        """
        self._hooks: tuple[AgentHook, ...] = tuple(hooks)

    @property
    def hooks(self) -> tuple[AgentHook, ...]:
        """Return the registered hooks in forward order."""
        return self._hooks

    async def run_before_run(self, hook_context: HookContext) -> None:
        """Invoke ``before_run`` on all hooks in forward order.

        Args:
            hook_context: Shared per-run hook context.
        """
        hook: AgentHook
        for hook in self._hooks:
            await hook.before_run(hook_context)

    async def run_before_model(
        self,
        hook_context: HookContext,
        request: ModelRequest,
    ) -> ModelRequest:
        """Chain ``before_model`` transforms in forward order.

        Args:
            hook_context: Shared per-run hook context.
            request: Initial ``ModelRequest``.

        Returns:
            Final ``ModelRequest`` after all hooks have run.
        """
        current: ModelRequest = request
        hook: AgentHook
        for hook in self._hooks:
            updated: ModelRequest | None = await hook.before_model(
                hook_context, current
            )
            if updated is not None:
                current = updated
        return current

    async def run_after_model(
        self,
        hook_context: HookContext,
        result: Result[ModelResponse, str],
    ) -> Result[ModelResponse, str]:
        """Chain ``after_model`` transforms in reverse (onion) order.

        Args:
            hook_context: Shared per-run hook context.
            result: Model client result.

        Returns:
            Final result after all hooks have run.
        """
        current: Result[ModelResponse, str] = result
        hook: AgentHook
        for hook in reversed(self._hooks):
            updated: Result[ModelResponse, str] | None = await hook.after_model(
                hook_context, current
            )
            if updated is not None:
                current = updated
        return current

    async def run_before_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
    ) -> ToolCall | ToolResult:
        """Run ``before_tool_call`` hooks in forward order with short-circuiting.

        Args:
            hook_context: Shared per-run hook context.
            tool_call: Initial ``ToolCall``.

        Returns:
            The (possibly rewritten) ``ToolCall`` to execute, or a ``ToolResult``
            if a hook short-circuited execution.
        """
        current: ToolCall = tool_call
        hook: AgentHook
        for hook in self._hooks:
            decision: ToolCall | ToolResult | None = await hook.before_tool_call(
                hook_context, current
            )
            if isinstance(decision, ToolResult):
                return decision
            if decision is not None:
                current = decision
        return current

    async def run_after_tool_call(
        self,
        hook_context: HookContext,
        tool_call: ToolCall,
        tool_result: ToolResult,
    ) -> ToolResult:
        """Chain ``after_tool_call`` transforms in reverse (onion) order.

        Args:
            hook_context: Shared per-run hook context.
            tool_call: Tool invocation associated with ``tool_result``.
            tool_result: Initial ``ToolResult``.

        Returns:
            Final ``ToolResult`` after all hooks have run.
        """
        current: ToolResult = tool_result
        hook: AgentHook
        for hook in reversed(self._hooks):
            updated: ToolResult | None = await hook.after_tool_call(
                hook_context, tool_call, current
            )
            if updated is not None:
                current = updated
        return current

    async def run_after_run(
        self,
        hook_context: HookContext,
        result: AgentResult,
    ) -> None:
        """Invoke ``after_run`` on all hooks in reverse (onion) order.

        Args:
            hook_context: Shared per-run hook context.
            result: Final ``AgentResult`` for this run.
        """
        hook: AgentHook
        for hook in reversed(self._hooks):
            await hook.after_run(hook_context, result)
