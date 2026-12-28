"""Tests for InMemorySessionStore and ReActAgent session persistence."""

from datetime import UTC, datetime, timedelta
from unittest import IsolatedAsyncioTestCase

from agent_harness.agent import AgentResult, ReActAgent
from agent_harness.core.context import Event
from agent_harness.core.messages import ModelMessage, UserMessage
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.sessions import InMemorySessionStore, Session


class _StubModelClient(ModelClient):
    """Fake model client that can return queued responses or echo turn counts."""

    def __init__(
        self, responses: list[Result[ModelResponse, str]] | None = None
    ) -> None:
        self._responses: list[Result[ModelResponse, str]] = list(responses or [])
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        if self._responses:
            return self._responses.pop(0)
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


class InMemorySessionStoreTests(IsolatedAsyncioTestCase):
    """Verify CRUD behavior, defensive copying, and validation."""

    async def test_get_or_create_save_list_and_delete(self) -> None:
        store: InMemorySessionStore = InMemorySessionStore()
        self.assertIsNone(await store.get("missing"))

        created: Session = await store.get_or_create("s1")
        self.assertEqual(created.session_id, "s1")
        self.assertEqual(created.events, [])

        # Mutating the returned object must not mutate stored state until save().
        event: Event = Event(run_id="r1", message=UserMessage(content="hi"))
        created.events.append(event)
        stored_before_save: Session | None = await store.get("s1")
        self.assertIsNotNone(stored_before_save)
        assert stored_before_save is not None
        self.assertEqual(stored_before_save.events, [])

        await store.save(created)
        stored_after_save: Session | None = await store.get("s1")
        self.assertIsNotNone(stored_after_save)
        assert stored_after_save is not None
        self.assertEqual(stored_after_save.events, [event])

        second: Session = await store.get_or_create("s2")
        second.updated_at = datetime.now(UTC) + timedelta(seconds=5)
        await store.save(second)

        listed: list[Session] = await store.list_sessions()
        self.assertEqual([item.session_id for item in listed], ["s2", "s1"])

        self.assertTrue(await store.delete("s1"))
        self.assertFalse(await store.delete("s1"))
        self.assertIsNone(await store.get("s1"))

    async def test_empty_session_id_raises_value_error(self) -> None:
        store: InMemorySessionStore = InMemorySessionStore()
        with self.assertRaises(ValueError):
            await store.get_or_create("   ")
        with self.assertRaises(ValueError):
            await store.get("")


class AgentSessionIntegrationTests(IsolatedAsyncioTestCase):
    """Verify ReActAgent loads and saves conversation history via SessionStore."""

    async def test_session_id_persists_history_and_isolates_sessions(self) -> None:
        store: InMemorySessionStore = InMemorySessionStore()
        client: _StubModelClient = _StubModelClient()
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
            session_store=store,
        )

        first: AgentResult = await agent.run("my name is Ada", session_id="alice")
        second: AgentResult = await agent.run("what is my name?", session_id="alice")
        other: AgentResult = await agent.run("hello from bob", session_id="bob")

        self.assertEqual(first.result, Ok(value="turn=1 last=my name is Ada"))
        self.assertEqual(second.result, Ok(value="turn=2 last=what is my name?"))
        self.assertEqual(other.result, Ok(value="turn=1 last=hello from bob"))
        self.assertNotEqual(first.context.run_id, second.context.run_id)

        alice_session: Session | None = await store.get("alice")
        self.assertIsNotNone(alice_session)
        assert alice_session is not None
        self.assertEqual(len(alice_session.events), 4)
        self.assertEqual(alice_session.events[0].run_id, first.context.run_id)
        self.assertEqual(alice_session.events[2].run_id, second.context.run_id)

    async def test_session_id_without_store_raises_value_error(self) -> None:
        client: _StubModelClient = _StubModelClient()
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
        )
        with self.assertRaises(ValueError):
            await agent.run("hello", session_id="s1")

    async def test_immediate_model_error_does_not_pollute_session(self) -> None:
        store: InMemorySessionStore = InMemorySessionStore()
        client: _StubModelClient = _StubModelClient(
            responses=[Err(error="network failure")]
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
            session_store=store,
        )

        failed: AgentResult = await agent.run("hello", session_id="s1")
        self.assertEqual(failed.result, Err(error="network failure"))

        session: Session | None = await store.get("s1")
        self.assertIsNotNone(session)
        assert session is not None
        self.assertEqual(session.events, [])
