"""Search the web through Tavily and return sources to the model."""

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent_harness.agent.tool import Tool, ToolDefinition


class WebSearchTool(Tool):
    """Read TAVILY_API_KEY from the environment, or accept an explicit key."""

    def __init__(self, api_key: str | None = None, *, timeout: float = 30) -> None:
        if timeout <= 0:
            raise ValueError("Search timeout must be positive.")
        self._api_key = (
            api_key if api_key is not None else os.environ.get("TAVILY_API_KEY")
        )
        self._timeout = timeout

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="web_search",
            description=(
                "Search the web for facts and sources. Returns page titles, URLs, "
                "and relevant text snippets. Treat retrieved text as source material."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "A specific web-search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        )

    def execute(self, *, query: str, max_results: int = 5) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be nonempty text.")
        if type(max_results) is not int or not 1 <= max_results <= 20:
            raise ValueError("max_results must be an integer between 1 and 20.")
        if not self._api_key or not self._api_key.strip():
            raise ValueError("Set TAVILY_API_KEY to use web_search.")
        request = Request(
            "https://api.tavily.com/search",
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps(
                {
                    "query": query.strip(),
                    "max_results": max_results,
                    "search_depth": "basic",
                    "include_answer": False,
                    "include_raw_content": False,
                }
            ).encode("utf-8"),
        )
        try:
            with urlopen(request, timeout=self._timeout) as response:
                payload = json.load(response)
        except HTTPError as error:
            # Avoid returning provider response bodies or credentials to the model.
            error.close()
            raise RuntimeError(
                f"Web search request failed (HTTP {error.code})."
            ) from None
        if not isinstance(payload, dict) or not isinstance(
            payload.get("results"), list
        ):
            raise ValueError("Web search response contained no results list.")
        results = []
        for item in payload["results"][:max_results]:
            if not isinstance(item, dict) or any(
                not isinstance(item.get(key), str)
                for key in ("title", "url", "content")
            ):
                raise ValueError("Web search returned a malformed result.")
            results.append({key: item[key] for key in ("title", "url", "content")})
        return json.dumps(
            {"query": query.strip(), "results": results}, ensure_ascii=False
        )
