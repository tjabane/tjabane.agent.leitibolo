# Follow-up: cache web-tool results

Status: default caching implemented; additional controls and observability remain.

Repeated evaluations issue the same web searches and consume Tavily credits.
Persistent SQLite caching now lets identical searches reuse successful results
across runs for 24 hours. Eval agents enable it by default at
`.runs/cache/web_search.sqlite3`. Direct tool users can inject a `WebSearchCache`;
the agent factory accepts a cache path or None to disable caching.

Implemented:

- Key entries by provider, query, and search options, including result count.
- Expire entries and refetch after 24 hours by default; permit a custom lifetime
  when constructing the cache. Failed requests and malformed results are not saved.
- Keep credentials out of cache keys and saved cache metadata.

Follow-up work:

- Explicit refresh and cache-only modes. Programmatic bypass is already supported
  by setting `web_search_cache_path=None` or constructing a tool without a cache.
- Record cache hits and misses in traces so timing and credit usage are clear.
- Record whether an evaluation uses live or cached search results; use a fixed
  cache snapshot when comparing agent policies to reduce retrieval variation.
