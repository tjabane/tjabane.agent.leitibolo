"""Tests for InMemoryMemoryStore and SemanticMemoryHook."""

from datetime import UTC, datetime, timedelta
from unittest import IsolatedAsyncioTestCase

from agent_harness.agent import AgentResult, ReActAgent
from agent_harness.core.messages import ModelMessage
from agent_harness.library.result import Err, Ok, Result
from agent_harness.llm import ModelClient, ModelRequest, ModelResponse, StopReason
from agent_harness.memory import InMemoryMemoryStore, MemoryEntry, SemanticMemoryHook
from agent_harness.sessions import InMemorySessionStore


class _QueuedModelClient(ModelClient):
    """Fake model client returning queued responses and recording requests."""

    def __init__(self, responses: list[Result[ModelResponse, str]]) -> None:
        self._responses: list[Result[ModelResponse, str]] = list(responses)
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> Result[ModelResponse, str]:
        self.requests.append(request)
        return self._responses.pop(0)


class InMemoryMemoryStoreTests(IsolatedAsyncioTestCase):
    """Verify CRUD, deduplication, keyword search, and namespace isolation."""

    async def test_add_deduplicates_and_merges_tags(self) -> None:
        store: InMemoryMemoryStore = InMemoryMemoryStore()
        first: MemoryEntry = await store.add(
            MemoryEntry(content="User's name is Tjabane.", tags=("profile",))
        )
        duplicate: MemoryEntry = await store.add(
            MemoryEntry(content="  user's   name is tjabane. ", tags=("identity",))
        )

        self.assertEqual(duplicate.memory_id, first.memory_id)
        self.assertEqual(duplicate.tags, ("profile", "identity"))
        all_entries: list[MemoryEntry] = await store.list_memories()
        self.assertEqual(len(all_entries), 1)

    async def test_search_prefers_keyword_matches_and_falls_back_to_recent(
        self,
    ) -> None:
        store: InMemoryMemoryStore = InMemoryMemoryStore()
        now: datetime = datetime.now(UTC)
        await store.add(
            MemoryEntry(
                content="User prefers Python with explicit type annotations.",
                tags=("coding",),
                updated_at=now - timedelta(seconds=10),
            )
        )
        await store.add(
            MemoryEntry(
                content="User's name is Tjabane.",
                tags=("profile",),
                updated_at=now,
            )
        )
        await store.add(
            MemoryEntry(
                content="Other user's secret.",
                namespace="other-user",
                updated_at=now + timedelta(seconds=5),
            )
        )

        coding_hits: list[MemoryEntry] = await store.search("Python type annotations")
        self.assertEqual(len(coding_hits), 1)
        self.assertIn("Python", coding_hits[0].content)

        fallback_hits: list[MemoryEntry] = await store.search("tell me something")
        self.assertEqual(len(fallback_hits), 2)
        self.assertEqual(fallback_hits[0].content, "User's name is Tjabane.")

        other_hits: list[MemoryEntry] = await store.list_memories(
            namespace="other-user"
        )
        self.assertEqual(len(other_hits), 1)
        self.assertTrue(await store.delete(other_hits[0].memory_id))
        self.assertFalse(await store.delete(other_hits[0].memory_id))

    async def test_validation_rejects_empty_fields_and_nonpositive_limit(self) -> None:
        store: InMemoryMemoryStore = InMemoryMemoryStore()
        with self.assertRaises(ValueError):
            await store.add(MemoryEntry(content="   "))
        with self.assertRaises(ValueError):
            await store.search("hi", limit=0)


class SemanticMemoryHookTests(IsolatedAsyncioTestCase):
    """Verify automatic after_run extraction and cross-session before_model recall."""

    async def test_extracts_in_session_1_and_recalls_in_session_2(self) -> None:
        session_store: InMemorySessionStore = InMemorySessionStore()
        memory_store: InMemoryMemoryStore = InMemoryMemoryStore()
        client: _QueuedModelClient = _QueuedModelClient(
            responses=[
                # Session 1: agent answer
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="Nice to meet you, Tjabane!")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
                # Session 1: after_run memory extraction (with markdown JSON fence)
                Ok(
                    value=ModelResponse(
                        messages=[
                            ModelMessage(
                                content=(
                                    '```json\n["User\'s name is Tjabane.", '
                                    '"User likes concise answers."]\n```'
                                )
                            )
                        ],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
                # Session 2: agent answer
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="Your name is Tjabane.")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
                # Session 2: after_run extraction returns no new facts
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="[]")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
            ]
        )
        hook: SemanticMemoryHook = SemanticMemoryHook(
            memory_store=memory_store,
            model_client=client,
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
            session_store=session_store,
            hooks=[hook],
        )

        first: AgentResult = await agent.run(
            "My name is Tjabane and I like concise answers.",
            session_id="session-1",
        )
        self.assertEqual(first.result, Ok(value="Nice to meet you, Tjabane!"))

        saved: list[MemoryEntry] = await memory_store.list_memories()
        self.assertEqual(
            {entry.content for entry in saved},
            {"User's name is Tjabane.", "User likes concise answers."},
        )

        second: AgentResult = await agent.run(
            "What is my name?",
            session_id="session-2",
        )
        self.assertEqual(second.result, Ok(value="Your name is Tjabane."))

        # Request index 2 is Session 2's model call (0=s1 answer, 1=s1 extract, 2=s2)
        s2_request: ModelRequest = client.requests[2]
        self.assertIn("## Relevant User Memories", s2_request.instructions)
        self.assertIn("User's name is Tjabane.", s2_request.instructions)

    async def test_failed_run_skips_extraction_and_malformed_json_is_ignored(
        self,
    ) -> None:
        memory_store: InMemoryMemoryStore = InMemoryMemoryStore()
        client: _QueuedModelClient = _QueuedModelClient(
            responses=[
                Err(error="temporary failure"),
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="Hello!")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
                Ok(
                    value=ModelResponse(
                        messages=[ModelMessage(content="not valid json at all")],
                        stop_reason=StopReason.COMPLETED,
                    )
                ),
            ]
        )
        hook: SemanticMemoryHook = SemanticMemoryHook(
            memory_store=memory_store,
            model_client=client,
        )
        agent: ReActAgent = ReActAgent(
            instructions="Test assistant",
            model_client=client,
            tools=[],
            hooks=[hook],
        )

        failed: AgentResult = await agent.run("hi")
        self.assertEqual(failed.result, Err(error="temporary failure"))
        self.assertEqual(len(client.requests), 1)

        ok_run: AgentResult = await agent.run("hi again")
        self.assertEqual(ok_run.result, Ok(value="Hello!"))
        self.assertEqual(await memory_store.list_memories(), [])
