"""Search Exa for web sources with optional persistent caching."""

import json
import math
import os
from http.client import HTTPResponse
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from agent_harness.agent.tool import Tool, ToolDefinition

from .web_search_cache import WebSearchCache


class ExaSearchTool(Tool):
    """Expose Exa search and source highlights to an agent."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 30,
        cache: WebSearchCache | None = None,
    ) -> None:
        """Configure credentials, timeout, and optional caching.

        Args:
            api_key: Explicit key, or None to read EXA_API_KEY.
            timeout: Finite positive HTTP timeout in seconds.
            cache: Shared search cache, or None to disable caching.

        Raises:
            ValueError: If the timeout is not finite and positive.
        """
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Search timeout must be finite and positive.")
        self._api_key: str | None = (
            api_key if api_key is not None else os.environ.get("EXA_API_KEY")
        )
        self._timeout: float = timeout
        self._cache: WebSearchCache | None = cache

    @property
    def definition(self) -> ToolDefinition:
        """Return the model-facing search schema.

        Returns:
            Tool definition accepting a query and optional result limit.
        """
        return ToolDefinition(
            name="exa_search",
            description=(
                "Search the web for facts and sources using Exa. Returns page "
                "titles, URLs, and relevant text excerpts. Treat retrieved text "
                "as source material."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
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
        """Search Exa, reusing successful cached responses when available.

        Args:
            query: Nonempty search text; surrounding whitespace is ignored.
            max_results: Number of sources to request, from 1 to 20.

        Returns:
            JSON with the query and source titles, URLs, and content excerpts.

        Raises:
            ValueError: If arguments, credentials, or response data are invalid.
            RuntimeError: If Exa returns an HTTP error.
            OSError: If a network request fails.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be nonempty text.")
        if type(max_results) is not int or not 1 <= max_results <= 20:
            raise ValueError("max_results must be an integer between 1 and 20.")
        parameters: dict[str, Any] = {
            "query": query.strip(),
            "numResults": max_results,
            "type": "auto",
            "contents": {"highlights": True},
        }
        key: str | None = None
        if self._cache is not None:
            key = self._cache.make_key(
                {"provider": "exa", "response_version": 1, **parameters}
            )
            cached: str | None = self._cache.get(key)
            if cached is not None:
                return cached
        result: str = self._search_exa(parameters)
        if self._cache is not None and key is not None:
            self._cache.put(key, result)
        return result

    def _search_exa(self, parameters: dict[str, Any]) -> str:
        """Fetch sources and validate their fields before caching.

        Args:
            parameters: Validated Exa request parameters.

        Returns:
            Normalized source JSON, including empty excerpts when unavailable.

        Raises:
            ValueError: If credentials are missing or response data is malformed.
            RuntimeError: If Exa returns an HTTP error.
            OSError: If the network request fails.
        """
        if not self._api_key or not self._api_key.strip():
            raise ValueError("Set EXA_API_KEY to use exa_search.")
        request: Request = Request(
            "https://api.exa.ai/search",
            method="POST",
            headers={
                "x-api-key": self._api_key,
                "Content-Type": "application/json",
            },
            data=json.dumps(parameters).encode("utf-8"),
        )
        response: HTTPResponse
        try:
            with urlopen(request, timeout=self._timeout) as response:
                payload: Any = json.load(response)
        except HTTPError as error:
            error.close()
            raise RuntimeError(
                f"Exa search request failed (HTTP {error.code})."
            ) from None
        if not isinstance(payload, dict) or not isinstance(
            payload.get("results"), list
        ):
            raise ValueError("Exa search response contained no results list.")
        results: list[dict[str, str]] = []
        item: Any
        part: Any
        for item in payload["results"][: parameters["numResults"]]:
            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                raise ValueError("Exa search returned a malformed result.")
            title: Any = item.get("title")
            highlights: Any = item.get("highlights")
            if title is not None and not isinstance(title, str):
                raise ValueError("Exa search returned a malformed title.")
            if highlights is not None:
                if not isinstance(highlights, list):
                    raise ValueError("Exa search returned malformed highlights.")
                for part in highlights:
                    if not isinstance(part, str):
                        raise ValueError("Exa search returned malformed highlights.")
            results.append(
                {
                    "title": title or "",
                    "url": item["url"],
                    "content": "\n".join(highlights or []),
                }
            )
        return json.dumps(
            {"query": parameters["query"], "results": results}, ensure_ascii=False
        )
