"""Verify URL validation and HTML extraction without network access."""

import io
import json
import unittest
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import requests

from agent_harness.tools import WebBrowseTool


def make_response(
    text: str, *, content_type: str = "text/html", status: int = 200
) -> requests.Response:
    """Create a Requests response with a streamed fixture body.

    Args:
        text: Response body.
        content_type: Response media type.
        status: HTTP status code.

    Returns:
        Response using an in-memory byte stream.
    """
    response: requests.Response = requests.Response()
    response.status_code = status
    response.url = "https://example.org/article"
    response.headers["content-type"] = content_type
    response.raw = io.BytesIO(text.encode("utf-8"))
    return response


class WebBrowseTests(unittest.TestCase):
    """Exercise validation, content extraction, and Requests failure handling."""

    def test_extracts_title_text_and_final_source_url(self) -> None:
        response: requests.Response = make_response(
            "<html><head><title>Research &amp; Notes</title>"
            "<style>hidden css</style></head><body>"
            "<h1>Heading</h1><p>A useful quotation.</p>"
            "<script>secret script</script><noscript>JS notice</noscript>"
            "<template>template text</template>"
            "<table><tr><td>Cell A</td><td>Cell B</td></tr></table>"
            "</body></html>"
        )
        result: dict[str, str] = self.read_response(response)
        self.assertEqual(result["title"], "Research & Notes")
        self.assertEqual(result["source_url"], "https://example.org/article")
        self.assertEqual(result["text"], "Heading\nA useful quotation.\nCell A\nCell B")

    def test_invalid_arguments_never_open_a_connection(self) -> None:
        options: dict[str, Any]
        constructor: Mock
        with patch("agent_harness.tools.web.browsing.requests.Session") as constructor:
            for options in (
                {},
                {"url": "https://example.org", "extra": True},
                {"url": None},
                {"url": " "},
                {"url": "example.org"},
                {"url": "file:///etc/passwd"},
                {"url": "https://"},
                {"url": "https://user:password@example.org"},
                {"url": "https://example.org:99999"},
                {"url": "https://example.org:abc"},
                {"url": "https://exa mple.org"},
            ):
                with (
                    self.subTest(options=options),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    WebBrowseTool().execute(**options)
            constructor.assert_not_called()

    def test_missing_title_is_allowed(self) -> None:
        result: dict[str, str] = self.read_response(make_response("<p>Hello</p>"))
        self.assertEqual(result["title"], "")
        self.assertEqual(result["text"], "Hello")

    def test_rejects_binary_content_and_empty_pages(self) -> None:
        response: requests.Response
        for response in (
            make_response("binary", content_type="application/pdf"),
            make_response("<body/>"),
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.read_response(response)

    def test_download_limit_is_enforced(self) -> None:
        with self.assertRaisesRegex(ValueError, "size limit"):
            self.read_response(make_response("<p>Too long</p>"), max_bytes=5)

    def test_http_errors_do_not_expose_response_body(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"\(HTTP 403\)\.$"):
            self.read_response(make_response("private error body", status=403))

    def test_timeout_is_reported_as_tool_error(self) -> None:
        session: MagicMock = MagicMock()
        session.__enter__.return_value = session
        session.get.side_effect = requests.Timeout("private details")
        with (
            patch(
                "agent_harness.tools.web.browsing.requests.Session",
                return_value=session,
            ),
            self.assertRaisesRegex(RuntimeError, "failed or timed out"),
        ):
            WebBrowseTool().execute(url="https://example.org")
        session.__exit__.assert_called_once()

    def read_response(
        self, response: requests.Response, *, max_bytes: int = 2_000_000
    ) -> dict[str, str]:
        """Extract a fixture using the real Requests response stream.

        Args:
            response: Response fixture returned by the session.
            max_bytes: Download limit to configure on the tool.

        Returns:
            Decoded tool output.
        """
        session: MagicMock = MagicMock()
        session.__enter__.return_value = session
        session.get.return_value = response
        close: Mock
        try:
            with (
                patch(
                    "agent_harness.tools.web.browsing.requests.Session",
                    return_value=session,
                ),
                patch.object(response, "close", wraps=response.close) as close,
            ):
                return json.loads(
                    WebBrowseTool(max_bytes=max_bytes).execute(
                        url=" https://example.org/start "
                    )
                )
        finally:
            session.get.assert_called_once_with(
                "https://example.org/start",
                timeout=30,
                stream=True,
                headers={"User-Agent": "agent-harness/0.1 (web page reader)"},
            )
            self.assertEqual(session.max_redirects, 5)
            close.assert_called_once()
            session.__exit__.assert_called_once()
