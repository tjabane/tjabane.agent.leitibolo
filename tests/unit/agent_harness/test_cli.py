"""Tests for the interactive terminal CLI loop with InMemorySessionStore."""

from collections.abc import Iterator
from unittest import IsolatedAsyncioTestCase

from agent_harness.agent import ReActAgent
from agent_harness.cli import run_chat_loop
from agent_harness.core.messages import ModelMessage, UserMessage
from agent_harness.library.result import Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.sessions import InMemorySessionStore


class _EchoModelClient(ModelClient):
    """Fake model client that echoes the received user message count."""

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        user_messages: list[str] = [
            msg.content
            for msg in request.messages
            if isinstance(msg, UserMessage)
        ]
        reply: str = f"turn={len(user_messages)} last={user_messages[-1]}"
        return Ok(
            value=ModelResponse(
                messages=[ModelMessage(content=reply)],
                stop_reason=StopReason.COMPLETED,
            )
        )


class TerminalChatCliTests(IsolatedAsyncioTestCase):
    """Verify the terminal REPL preserves session history and resets on /new."""

    async def test_chat_loop_persists_turns_and_rotates_on_new(self) -> None:
        store: InMemorySessionStore = InMemorySessionStore()
        client: _EchoModelClient = _EchoModelClient()
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
            session_store=store,
        )

        inputs: Iterator[str] = iter(
            ["hello there", "remember me?", "/new", "fresh start", "/exit"]
        )
        outputs: list[str] = []
        final_session_id: str = await run_chat_loop(
            agent,
            session_id="initial-session",
            input_fn=lambda _prompt: next(inputs),
            output_fn=outputs.append,
        )

        self.assertNotEqual(final_session_id, "initial-session")
        self.assertTrue(
            any("Agent> turn=1 last=hello there" in line for line in outputs)
        )
        self.assertTrue(
            any("Agent> turn=2 last=remember me?" in line for line in outputs)
        )
        self.assertTrue(
            any("Agent> turn=1 last=fresh start" in line for line in outputs)
        )
        self.assertEqual(len(await store.list_sessions()), 2)
