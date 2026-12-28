"""Search the web through Tavily and return sources to the model."""

import json
import math
import os
from http.client import HTTPResponse
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent_harness.tools.base import Tool, ToolDefinition

from .cache import WebSearchCache

_MAX_QUERY_LENGTH: int = 400


class WebSearchTool(Tool):
    """Read TAVILY_API_KEY from the environment, or accept an explicit key."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 30,
        cache: WebSearchCache | None = None,
    ) -> None:
        """Configure Tavily access and an optional persistent cache.

        Args:
            api_key: Explicit key, or None to read TAVILY_API_KEY.
            timeout: Timeout in seconds for live searches.
            cache: Shared response cache, or None to disable caching.

        Raises:
            ValueError: If the timeout is not positive.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Search timeout must be finite and positive.")
        self._api_key: str | None = (
            api_key if api_key is not None else os.environ.get("TAVILY_API_KEY")
        )
        self._timeout: float = timeout
        self._cache: WebSearchCache | None = cache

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
        """Return cached sources or fetch and cache a successful Tavily response.

        Args:
            query: Search text; surrounding whitespace is ignored.
            max_results: Maximum number of results, from 1 to 20.

        Returns:
            JSON containing the query and source titles, URLs, and excerpts.

        Raises:
            ValueError: If arguments are invalid, a live search lacks credentials,
                or the provider response is malformed.
            RuntimeError: If Tavily returns an HTTP error.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be nonempty text.")
        cleaned_query: str = query.strip()
        if not any(character.isalnum() for character in cleaned_query):
            raise ValueError(
                "Search query must contain at least one letter or digit."
            )
        if len(cleaned_query) > _MAX_QUERY_LENGTH:
            raise ValueError(
                f"Search query must be at most {_MAX_QUERY_LENGTH} characters."
            )
        if type(max_results) is not int or not 1 <= max_results <= 20:
            raise ValueError("max_results must be an integer between 1 and 20.")
        parameters: dict[str, Any] = {
            "query": cleaned_query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        key: str | None = None
        if self._cache is not None:
            key = self._cache.make_key(
                {"provider": "tavily", "response_version": 1, **parameters}
            )
            cached: str | None = self._cache.get(key)
            if cached is not None:
                return cached

        result: str = self._search_tavily(parameters)
        if self._cache is not None and key is not None:
            self._cache.put(key, result)
        return result

    def _search_tavily(self, parameters: dict[str, Any]) -> str:
        """Execute a live search and validate the response before caching.

        Args:
            parameters: Validated Tavily search parameters.

        Returns:
            JSON containing normalized source results.
        """
        if not self._api_key or not self._api_key.strip():
            raise ValueError("Set TAVILY_API_KEY to use web_search.")
        request: Request = Request(
            "https://api.tavily.com/search",
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            data=json.dumps(parameters).encode("utf-8"),
        )
        response: HTTPResponse
        try:
            with urlopen(request, timeout=self._timeout) as response:
                payload: Any = json.load(response)
        except HTTPError as error:
            # Avoid returning provider response bodies or credentials to the model.
            error.close()
            if error.code == 400:
                raise RuntimeError(
                    "Web search request failed (HTTP 400): query was rejected "
                    "by the search provider. Try a shorter, simpler query."
                ) from None
            raise RuntimeError(
                f"Web search request failed (HTTP {error.code})."
            ) from None
        if not isinstance(payload, dict) or not isinstance(
            payload.get("results"), list
        ):
            raise ValueError("Web search response contained no results list.")
        results: list[dict[str, str]] = []
        item: Any
        for item in payload["results"][: parameters["max_results"]]:
            if not isinstance(item, dict) or any(
                not isinstance(item.get(key), str)
                for key in ("title", "url", "content")
            ):
                raise ValueError("Web search returned a malformed result.")
            results.append({key: item[key] for key in ("title", "url", "content")})
        return json.dumps(
            {"query": parameters["query"], "results": results}, ensure_ascii=False
        )
