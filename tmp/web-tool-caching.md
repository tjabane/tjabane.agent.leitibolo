# Follow-up: cache web-tool results

Status: needed; not implemented.

Repeated evaluations issue the same web searches and consume Tavily credits.
Add persistent caching so identical searches can reuse results across runs.

Requirements to consider:

- Key entries by provider, query, and search options, including result count.
- Support expiration and an explicit refresh/bypass option.
- Record cache hits and misses in traces so timing and credit usage are clear.
- Record whether an evaluation uses live or cached search results; use a fixed
  cache snapshot when comparing agent policies to reduce retrieval variation.
- Keep credentials out of cache keys and saved cache metadata.

No web-tool behavior was changed when recording this note.
