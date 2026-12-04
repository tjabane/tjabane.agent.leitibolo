"""Verify Exa requests, normalization, and caching without paid API calls."""

import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from agent_harness.tools import ExaSearchTool, WebSearchCache


class ExaSearchTests(unittest.TestCase):
    """Exercise the Exa API boundary and failure behavior."""

    def test_authenticated_request_and_normalized_sources(self) -> None:
        response: io.BytesIO = io.BytesIO(
            json.dumps(
                {
                    "results": [
                        {
                            "title": "Moon",
                            "url": "https://example.org",
                            "highlights": ["First excerpt", "Second excerpt"],
                        }
                    ]
                }
            ).encode()
        )
        send: Mock
        with patch(
            "agent_harness.tools.exa_search.urlopen", return_value=response
        ) as send:
            output: dict[str, Any] = json.loads(
                ExaSearchTool("private", timeout=7).execute(
                    query=" Moon ", max_results=3
                )
            )
        request: Request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.exa.ai/search")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("X-api-key"), "private")
        self.assertEqual(send.call_args.kwargs["timeout"], 7)
        self.assertEqual(
            json.loads(request.data),
            {
                "query": "Moon",
                "numResults": 3,
                "type": "auto",
                "contents": {"highlights": True},
            },
        )
        self.assertEqual(
            output,
            {
                "query": "Moon",
                "results": [
                    {
                        "title": "Moon",
                        "url": "https://example.org",
                        "content": "First excerpt\nSecond excerpt",
                    }
                ],
            },
        )
        self.assertNotIn("private", json.dumps(output))

    def test_environment_credentials_and_missing_optional_fields(self) -> None:
        with patch.dict(os.environ, {"EXA_API_KEY": "environment-key"}):
            tool: ExaSearchTool = ExaSearchTool()
        send: Mock
        with patch(
            "agent_harness.tools.exa_search.urlopen",
            return_value=io.BytesIO(b'{"results":[{"url":"https://example.org"}]}'),
        ) as send:
            output: dict[str, Any] = json.loads(tool.execute(query="test"))
        self.assertEqual(
            send.call_args.args[0].get_header("X-api-key"), "environment-key"
        )
        self.assertEqual(output["results"][0]["content"], "")
        self.assertEqual(output["results"][0]["title"], "")

    def test_invalid_arguments_and_missing_key_never_send_request(self) -> None:
        arguments: dict[str, Any]
        send: Mock
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("agent_harness.tools.exa_search.urlopen") as send,
        ):
            tool: ExaSearchTool = ExaSearchTool()
            with self.assertRaisesRegex(ValueError, "EXA_API_KEY"):
                tool.execute(query="test")
            for arguments in (
                {"query": " "},
                {"query": None},
                {"query": "x", "max_results": True},
                {"query": "x", "max_results": 0},
                {"query": "x", "max_results": 21},
                {"query": "x", "max_results": 1.5},
            ):
                with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                    tool.execute(**arguments)
            send.assert_not_called()
        timeout: float
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                ExaSearchTool(timeout=timeout)

    def test_failures_are_not_cached_and_http_details_are_hidden(self) -> None:
        directory: str
        send: Mock
        with TemporaryDirectory() as directory:
            tool: ExaSearchTool = ExaSearchTool(
                "private", cache=WebSearchCache(Path(directory) / "cache.db")
            )
            error: HTTPError = HTTPError(
                "https://api.exa.ai/search",
                402,
                "Payment Required",
                {},
                io.BytesIO(b"private provider details"),
            )
            with patch(
                "agent_harness.tools.exa_search.urlopen",
                side_effect=[error, io.BytesIO(b'{"results":[]}')],
            ) as send:
                with self.assertRaisesRegex(RuntimeError, "HTTP 402") as raised:
                    tool.execute(query="test")
                self.assertNotIn("private", str(raised.exception))
                self.assertEqual(json.loads(tool.execute(query="test"))["results"], [])
                self.assertEqual(send.call_count, 2)
        with (
            patch(
                "agent_harness.tools.exa_search.urlopen",
                side_effect=URLError("offline"),
            ),
            self.assertRaises(URLError),
        ):
            ExaSearchTool("private").execute(query="test")

    def test_cache_reuse_without_credentials_and_provider_isolation(self) -> None:
        directory: str
        send: Mock
        with TemporaryDirectory() as directory:
            cache: WebSearchCache = WebSearchCache(Path(directory) / "cache.db")
            with patch(
                "agent_harness.tools.exa_search.urlopen",
                side_effect=[
                    io.BytesIO(b'{"results":[]}'),
                    io.BytesIO(b'{"results":[]}'),
                ],
            ) as send:
                expected: str = ExaSearchTool("key", cache=cache).execute(query="test")
                self.assertEqual(
                    ExaSearchTool("", cache=cache).execute(query=" test "), expected
                )
                ExaSearchTool("key", cache=cache).execute(query="test", max_results=2)
                self.assertEqual(send.call_count, 2)
            self.assertNotEqual(
                cache.make_key({"provider": "exa", "query": "test"}),
                cache.make_key({"provider": "tavily", "query": "test"}),
            )

    def test_malformed_responses_are_rejected_before_caching(self) -> None:
        payload: Any
        directory: str
        send: Mock
        with TemporaryDirectory() as directory:
            tool: ExaSearchTool = ExaSearchTool(
                "key", cache=WebSearchCache(Path(directory) / "cache.db")
            )
            for payload in (
                {},
                {"results": None},
                {"results": [None]},
                {"results": [{"url": 123}]},
                {"results": [{"url": "url", "title": 123}]},
                {"results": [{"url": "url", "highlights": "text"}]},
                {"results": [{"url": "url", "highlights": [123]}]},
            ):
                with (
                    self.subTest(payload=payload),
                    patch(
                        "agent_harness.tools.exa_search.urlopen",
                        return_value=io.BytesIO(json.dumps(payload).encode()),
                    ) as send,
                    self.assertRaises(ValueError),
                ):
                    tool.execute(query="test")
                send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
