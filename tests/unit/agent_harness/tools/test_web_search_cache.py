"""Check persistent search caching without making provider requests."""

import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import URLError

from agent_harness.tools import WebSearchCache, WebSearchTool


class WebSearchCacheTests(unittest.TestCase):
    """Verify cache reuse, expiration, request identity, and failure handling."""

    def setUp(self) -> None:
        self.directory: TemporaryDirectory[str] = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path: Path = Path(self.directory.name) / "nested" / "search.sqlite3"
        self.cache: WebSearchCache = WebSearchCache(self.path, ttl_seconds=10)

    def test_independent_worker_caches_can_read_and_write_concurrently(self) -> None:
        barrier: threading.Barrier = threading.Barrier(4)

        def write_and_read(index: int) -> str | None:
            cache: WebSearchCache = WebSearchCache(self.path)
            barrier.wait(timeout=3)
            cache.put(str(index), json.dumps({"worker": index}))
            cache.put("shared", json.dumps({"worker": index}))
            return cache.get(str(index))

        pool: ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            results: list[str | None] = list(pool.map(write_and_read, range(4)))
        self.assertEqual(
            [json.loads(value)["worker"] for value in results], [0, 1, 2, 3]
        )
        self.assertIn(json.loads(self.cache.get("shared"))["worker"], range(4))

    def test_hit_persists_across_tool_and_cache_instances(self) -> None:
        tool: WebSearchTool = WebSearchTool(api_key="secret", cache=self.cache)
        send: Mock
        first: str
        second: str
        with patch(
            "agent_harness.tools.web_search.urlopen",
            return_value=io.BytesIO(b'{"results": []}'),
        ) as send:
            first = tool.execute(query=" Moon ")
            # A cached hit needs neither credentials nor another HTTP request.
            other: WebSearchTool = WebSearchTool(
                api_key="", cache=WebSearchCache(self.path)
            )
            second = other.execute(query="Moon")
        self.assertEqual(first, second)
        self.assertEqual(json.loads(second), {"query": "Moon", "results": []})
        send.assert_called_once()

    def test_expired_entry_is_refetched_and_replaced(self) -> None:
        tool: WebSearchTool = WebSearchTool(api_key="secret", cache=self.cache)
        send: Mock
        clock: Mock
        updated: str
        with (
            patch(
                "agent_harness.tools.web_search_cache.time", return_value=100
            ) as clock,
            patch(
                "agent_harness.tools.web_search.urlopen",
                side_effect=[
                    io.BytesIO(b'{"results": []}'),
                    io.BytesIO(
                        b'{"results": [{"title": "New", "url": "u", "content": "c"}]}'
                    ),
                ],
            ) as send,
        ):
            tool.execute(query="Moon")
            clock.return_value = 109
            tool.execute(query="Moon")
            self.assertEqual(send.call_count, 1)
            clock.return_value = 110
            updated = tool.execute(query="Moon")
            self.assertEqual(json.loads(updated)["results"][0]["title"], "New")
            clock.return_value = 111
            self.assertEqual(tool.execute(query="Moon"), updated)
            self.assertEqual(send.call_count, 2)

    def test_query_case_punctuation_and_result_count_have_distinct_entries(
        self,
    ) -> None:
        tool: WebSearchTool = WebSearchTool(api_key="secret", cache=self.cache)
        send: Mock
        with patch(
            "agent_harness.tools.web_search.urlopen",
            side_effect=lambda *args, **kwargs: io.BytesIO(b'{"results": []}'),
        ) as send:
            tool.execute(query="Moon", max_results=5)
            tool.execute(query="Moon", max_results=3)
            tool.execute(query="moon", max_results=5)
            tool.execute(query="Moon?", max_results=5)
            tool.execute(query=" Moon ", max_results=5)
        self.assertEqual(send.call_count, 4)

    def test_keys_include_provider_and_options_independent_of_field_order(self) -> None:
        request: dict[str, str | int] = {
            "provider": "tavily",
            "query": "Moon",
            "max_results": 5,
        }
        # Dictionary ordering must not prevent reuse of an otherwise identical search.
        key: str = self.cache.make_key(request)
        self.assertEqual(
            key, self.cache.make_key(dict(reversed(list(request.items()))))
        )
        self.assertNotEqual(key, self.cache.make_key({**request, "provider": "other"}))
        self.assertNotEqual(
            key, self.cache.make_key({**request, "search_depth": "advanced"})
        )

    def test_failures_are_not_cached_and_successful_retry_is_cached(self) -> None:
        tool: WebSearchTool = WebSearchTool(api_key="secret", cache=self.cache)
        failure: Exception | io.BytesIO
        expected_error: type[Exception]
        query: str
        send: Mock
        for query, failure, expected_error in (
            ("network", URLError("offline"), URLError),
            ("malformed", io.BytesIO(b'{"results": null}'), ValueError),
        ):
            with (
                self.subTest(query=query),
                patch(
                    "agent_harness.tools.web_search.urlopen",
                    side_effect=[failure, io.BytesIO(b'{"results": []}')],
                ) as send,
            ):
                with self.assertRaises(expected_error):
                    tool.execute(query=query)
                tool.execute(query=query)
                tool.execute(query=query)
                self.assertEqual(send.call_count, 2)

    def test_invalid_arguments_do_not_use_cache_or_network(self) -> None:
        cache: Mock = Mock(spec=WebSearchCache)
        tool: WebSearchTool = WebSearchTool(api_key="secret", cache=cache)
        send: Mock
        with patch("agent_harness.tools.web_search.urlopen") as send:
            with self.assertRaises(ValueError):
                tool.execute(query=" ")
            with self.assertRaises(ValueError):
                tool.execute(query="Moon", max_results=True)
        cache.get.assert_not_called()
        send.assert_not_called()

    def test_rejects_invalid_expiration(self) -> None:
        lifetime: float
        for lifetime in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(lifetime=lifetime), self.assertRaises(ValueError):
                WebSearchCache(self.path, ttl_seconds=lifetime)
