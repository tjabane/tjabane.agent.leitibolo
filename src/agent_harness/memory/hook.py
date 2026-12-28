"""Lifecycle hook for automatic cross-session semantic memory recall and extraction."""

import json
import re
from dataclasses import replace

from agent_harness.agent.base import AgentResult
from agent_harness.core.messages import ModelMessage, UserMessage
from agent_harness.hooks import AgentHook, HookContext
from agent_harness.library.result import Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse

from .store import MemoryEntry, MemoryStore

_RECALLED_STATE_KEY: str = "semantic_memory.recalled"
_FENCE_RE: re.Pattern[str] = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_EXTRACTION_INSTRUCTIONS: str = (
    "You extract durable, long-term semantic facts and preferences about the "
    "user from a single conversation turn.\n"
    "Rules:\n"
    "- Extract only stable facts, preferences, identity details, or standing "
    "instructions useful in future sessions (for example: name, role, "
    "preferred tools/style, ongoing projects).\n"
    "- Ignore transient questions, greetings, one-off calculations, or facts "
    "already listed under Existing Memories.\n"
    "- Return ONLY a JSON array of short, standalone strings (e.g. "
    '["User\'s name is Ada.", "User prefers concise answers."]). '
    "Return [] if there are no new durable facts."
)


def _parse_extracted_facts(raw_text: str) -> list[str]:
    """Parse a JSON array of memory fact strings from model output.

    Args:
        raw_text: Raw text returned by the extraction model call.

    Returns:
        List of cleaned non-empty fact strings; empty list if parsing fails.
    """
    cleaned: str = raw_text.strip()
    fence_match: re.Match[str] | None = _FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    try:
        parsed: object = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    facts: list[str] = []
    item: object
    for item in parsed:
        if isinstance(item, str) and item.strip():
            facts.append(item.strip())
    return facts


class SemanticMemoryHook(AgentHook):
    """Recall relevant memories before model turns and extract new facts after runs."""

    def __init__(
        self,
        memory_store: MemoryStore,
        model_client: ModelClient,
        *,
        namespace: str = "default",
        max_memories: int = 5,
    ) -> None:
        """Configure the semantic memory hook.

        Args:
            memory_store: Async store used to search and persist memories.
            model_client: Model client used in ``after_run`` to extract durable
                facts from completed turns.
            namespace: Logical namespace scoping recalled and stored memories.
            max_memories: Maximum number of memories injected per run.

        Raises:
            ValueError: If ``namespace`` is empty or ``max_memories`` is not positive.
        """
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string.")
        if type(max_memories) is not int or max_memories <= 0:
            raise ValueError("max_memories must be a positive integer.")
        self._memory_store: MemoryStore = memory_store
        self._model_client: ModelClient = model_client
        self._namespace: str = namespace.strip()
        self._max_memories: int = max_memories

    async def before_run(self, hook_context: HookContext) -> None:
        """Search ``MemoryStore`` once at run start and cache hits in hook state.

        Args:
            hook_context: Shared per-run hook context.
        """
        recalled: list[MemoryEntry] = await self._memory_store.search(
            hook_context.query,
            namespace=self._namespace,
            limit=self._max_memories,
        )
        hook_context.state[_RECALLED_STATE_KEY] = recalled

    async def before_model(
        self,
        hook_context: HookContext,
        request: ModelRequest,
    ) -> ModelRequest | None:
        """Inject recalled memories into ``request.instructions`` when available.

        Args:
            hook_context: Shared per-run hook context.
            request: Outgoing model request.

        Returns:
            Updated ``ModelRequest`` with a memories section, or ``None`` if no
            memories were recalled.
        """
        recalled: list[MemoryEntry] = hook_context.state.get(_RECALLED_STATE_KEY, [])
        if not recalled:
            return None
        bullets: str = "\n".join(f"- {entry.content}" for entry in recalled)
        memory_block: str = f"## Relevant User Memories\n{bullets}"
        return replace(
            request,
            instructions=f"{request.instructions}\n\n{memory_block}",
        )

    async def after_run(
        self,
        hook_context: HookContext,
        result: AgentResult,
    ) -> None:
        """Extract and save new durable facts after a successful agent run.

        Args:
            hook_context: Shared per-run hook context.
            result: Final ``AgentResult`` for this run.
        """
        if not isinstance(result.result, Ok):
            return None

        existing: list[MemoryEntry] = await self._memory_store.list_memories(
            namespace=self._namespace
        )
        existing_block: str = (
            "\n".join(f"- {entry.content}" for entry in existing)
            if existing
            else "(none)"
        )
        prompt: str = (
            f"Existing Memories:\n{existing_block}\n\n"
            f"User message:\n{hook_context.query}\n\n"
            f"Assistant reply:\n{result.result.value}"
        )
        extraction_request: ModelRequest = ModelRequest(
            instructions=_EXTRACTION_INSTRUCTIONS,
            messages=[UserMessage(content=prompt)],
            tools=[],
            tool_choice="none",
        )
        extraction_result: Result[
            ModelResponse, str
        ] = await self._model_client.generate(extraction_request)
        if not isinstance(extraction_result, Ok):
            return None

        model_message: ModelMessage | None = next(
            (
                msg
                for msg in extraction_result.value.messages
                if isinstance(msg, ModelMessage)
            ),
            None,
        )
        if model_message is None:
            return None

        fact: str
        for fact in _parse_extracted_facts(model_message.content):
            await self._memory_store.add(
                MemoryEntry(content=fact, namespace=self._namespace)
            )
        return None
