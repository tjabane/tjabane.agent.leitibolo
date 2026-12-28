"""Web search requests and failure handling without real API calls."""

import io
import json
import os
import unittest
from unittest.mock import AsyncMock, patch
from urllib.error import HTTPError, URLError

from agent_harness.agent import ReActAgent as Agent
from agent_harness.core.messages import ModelMessage, ToolCall, ToolResult
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelClient, ModelResponse, StopReason
from agent_harness.tools import WebSearchTool


class WebSearchTests(unittest.TestCase):
    def test_search_returns_sources_and_sends_authenticated_request(self) -> None:
        source = {
            "title": "Moon",
            "url": "https://en.wikipedia.org/wiki/Moon",
            "content": "A relevant source excerpt.",
            "score": 0.95,
        }
        response = io.BytesIO(json.dumps({"results": [source]}).encode())
        tool = WebSearchTool(api_key="test-secret", timeout=10)
        with patch(
            "agent_harness.tools.web.search.urlopen", return_value=response
        ) as send:
            result = json.loads(
                tool.execute(query=" Moon minimum perigee ", max_results=3)
            )

        self.assertEqual(
            result,
            {
                "query": "Moon minimum perigee",
                "results": [{key: source[key] for key in ("title", "url", "content")}],
            },
        )
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.tavily.com/search")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        self.assertEqual(send.call_args.kwargs["timeout"], 10)
        self.assertEqual(
            json.loads(request.data),
            {
                "query": "Moon minimum perigee",
                "max_results": 3,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
            },
        )
        self.assertNotIn("test-secret", json.dumps(result))

    def test_environment_key_is_used(self) -> None:
        with patch.dict(os.environ, {"TAVILY_API_KEY": "environment-secret"}):
            tool = WebSearchTool()
        with patch(
            "agent_harness.tools.web.search.urlopen",
            return_value=io.BytesIO(b'{"results": []}'),
        ) as send:
            result = tool.execute(query="test")
        self.assertEqual(json.loads(result)["results"], [])
        self.assertEqual(
            send.call_args.args[0].get_header("Authorization"),
            "Bearer environment-secret",
        )

    def test_missing_key_and_invalid_arguments_do_not_call_api(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            tool = WebSearchTool()
        with patch("agent_harness.tools.web.search.urlopen") as send:
            with self.assertRaisesRegex(ValueError, "Set TAVILY_API_KEY"):
                tool.execute(query="test")
            for arguments in (
                {"query": ""},
                {"query": " "},
                {"query": ":"},
                {"query": "...?!"},
                {"query": "a" * 401},
                {"query": None},
                {"query": "test", "max_results": 0},
                {"query": "test", "max_results": 21},
                {"query": "test", "max_results": True},
            ):
                with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                    tool.execute(**arguments)
            send.assert_not_called()

    def test_api_errors_do_not_expose_response_body(self) -> None:
        error = HTTPError(
            "https://api.tavily.com/search",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b"provider-details-test-secret"),
        )
        tool = WebSearchTool(api_key="test-secret")
        with patch("agent_harness.tools.web.search.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, r"HTTP 401") as raised:
                tool.execute(query="test")
        self.assertNotIn("test-secret", str(raised.exception))

    def test_http_400_returns_actionable_error_without_response_body(self) -> None:
        error: HTTPError = HTTPError(
            "https://api.tavily.com/search",
            400,
            "Bad Request",
            {},
            io.BytesIO(b"secret-provider-body"),
        )
        tool: WebSearchTool = WebSearchTool(api_key="test-secret")
        with patch("agent_harness.tools.web.search.urlopen", side_effect=error):
            with self.assertRaisesRegex(
                RuntimeError, r"HTTP 400.*shorter, simpler query"
            ) as raised:
                tool.execute(query="test query")
        self.assertNotIn("secret-provider-body", str(raised.exception))

    def test_rejects_malformed_provider_responses(self) -> None:
        tool = WebSearchTool(api_key="test-secret")
        for payload in (
            {},
            {"results": None},
            {"results": [{"url": "missing fields"}]},
        ):
            with (
                self.subTest(payload=payload),
                patch(
                    "agent_harness.tools.web.search.urlopen",
                    return_value=io.BytesIO(json.dumps(payload).encode()),
                ),
                self.assertRaises(ValueError),
            ):
                tool.execute(query="test")


class WebSearchAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_network_failure_is_sent_to_model_as_tool_error(self) -> None:
        tool = WebSearchTool(api_key="test-secret")
        model = AsyncMock(spec=ModelClient)
        model.generate.side_effect = [
            Ok(
                ModelResponse(
                    StopReason.TOOL_CALL,
                    [
                        ToolCall(
                            "search_1", "web_search", {"query": "Moon minimum perigee"}
                        )
                    ],
                )
            ),
            Ok(
                ModelResponse(
                    StopReason.COMPLETED, [ModelMessage("Search unavailable.")]
                )
            ),
        ]
        agent = Agent("Search for the answer.", model, [tool])
        with patch(
            "agent_harness.tools.web.search.urlopen",
            side_effect=URLError("Network down"),
        ):
            result = await agent.run("Find the Moon's minimum perigee.")

        self.assertEqual(result.result, Ok("Search unavailable."))
        request = model.generate.await_args_list[1].args[0]
        tool_result = request.messages[-1]
        self.assertIsInstance(tool_result, ToolResult)
        self.assertEqual(tool_result.call_id, "search_1")
        self.assertIsInstance(tool_result.outcome, Err)
        self.assertIn("Network down", tool_result.outcome.error)
        self.assertEqual(model.generate.await_count, 2)


if __name__ == "__main__":
    unittest.main()
