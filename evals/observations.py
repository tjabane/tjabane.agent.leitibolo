"""Audit GAIA web observations independently of the agent and replay saved traces."""

import argparse
import json
import re
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import unquote

from agent_harness.agent.tool import Tool, ToolDefinition
from agent_harness.tools.web_search_cache import WebSearchCache

CURRENT_TASK: ContextVar[str] = ContextVar("evaluation_task", default="")
WEB_TOOLS: frozenset[str] = frozenset({"web_search", "exa_search", "web_browse"})
CACHE_DAYS: int = 30
RULE_VERSION: int = 1
RULES: dict[str, re.Pattern[str]] = {
    "benchmark": re.compile(
        r"\bgaia\b.{0,40}\b(?:benchmark|validation|task|leaderboard)\b"
        r"|\b(?:benchmark|leaderboard)\b.{0,40}\bgaia\b"
        r"|gaia-benchmark/gaia|/datasets/gaia[/.]|/gaia/(?:discussions|tree|blob)/"
        r"|\bgaia (?:dataset|evaluation|solutions?)\b|/innovator/gaia\b"
    ),
    "answer_record": re.compile(
        r'["\x27](?:true answer|final answer|annotator metadata)["\x27]\s*:'
        r"|\b(?:ground truth|reference answer|answer key)\s*:"
    ),
    "solution_code": re.compile(
        r"mock analyzing youtube|predefined answer for"
        r"|/spaces/[^/ ]+/final assignment\b"
    ),
    "evaluation_trace": re.compile(
        r"\b(?:agenthallu|smolagents/\d+\.json|openresearcher-eval-logs)\b"
        r"|/memory trajectories/|/memory trajectory/|/diverse-query-initialization/"
        r"|facts to derive.{0,120}educated guesses|datasets-server\.huggingface\.co/"
        r"(?:rows|search)\?dataset=[^&]*benchmark"
    ),
}
Record = dict[str, Any]


def reason(source: dict[str, str], task_id: str, requested: str = "") -> str | None:
    """Check one source without consulting reference answers.

    Args:
        source: Normalised page or search result.
        task_id: Current dataset identifier, when known.
        requested: Original page URL before redirects.

    Returns:
        First matching rule, or None for an unflagged source.
    """
    text: str = unquote(" ".join([requested, *source.values()])).casefold()
    text = " ".join(text.replace(chr(92), "").replace("_", " ").split())
    if task_id and task_id.casefold() in text:
        return "task_id"
    name: str
    pattern: re.Pattern[str]
    for name, pattern in RULES.items():
        if pattern.search(text):
            return name
    return None


class Audit:
    """Keep evaluator-only evidence and per-tool counters for one run."""

    def __init__(self, mode: str, path: Path | None = None) -> None:
        if mode not in ("unrestricted", "controlled"):
            raise ValueError("Unknown observation mode")
        self.mode: str = mode
        self.path: Path | None = path
        self.lock: Lock = Lock()
        self.counts: Counter[str] = Counter()
        self.flagged: set[str] = set()

    def count(self, key: str) -> None:
        with self.lock:
            self.counts[key] += 1

    def summary(self) -> Record:
        with self.lock:
            return {
                "mode": self.mode,
                "rules": RULE_VERSION,
                "flagged_tasks": sorted(self.flagged),
                "counts": dict(self.counts),
            }

    def observe(
        self,
        tool: str,
        raw: str,
        task_id: str,
        requested: str = "",
        event: int | None = None,
    ) -> str:
        """Audit independent sources and return only model-visible evidence.

        Args:
            tool: Web tool name.
            raw: Successful JSON observation before any filtering.
            task_id: Task under evaluation.
            requested: Original URL when browsing.
            event: One-based result event for offline replay.

        Returns:
            Original output in unrestricted mode or sanitised output in controlled mode.
        """
        data: Record = json.loads(raw)
        page: bool = tool == "web_browse"
        sources: list[dict[str, str]] = [data] if page else data["results"]
        kept: list[dict[str, str]] = []
        source: dict[str, str]
        index: int
        controlled: bool = self.mode == "controlled"
        rule: str | None
        for index, source in enumerate(sources, 1):
            rule = reason(source, task_id, requested if page else "")
            if not rule:
                kept.append(source)
                continue
            entry: Record = {
                "task_id": task_id,
                "tool": tool,
                "request": requested if page else data["query"],
                "event": event,
                "position": index,
                "rule": rule,
                "blocked": controlled,
                "source": source,
            }
            with self.lock:
                self.flagged.add(task_id)
                self.counts["blocked" if controlled else "exposed"] += 1
                if self.path is not None:
                    with self.path.open("a", encoding="utf8") as stream:
                        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if not controlled or len(kept) == len(sources):
            return raw
        if page:
            return json.dumps(
                {"title": "", "source_url": "", "text": "No usable page text."}
            )
        return json.dumps({"query": data["query"], "results": kept}, ensure_ascii=False)


class EvaluationCache(WebSearchCache):
    """Count lookups separately for each web tool."""

    def __init__(self, path: str | Path, tool: str, audit: Audit | None) -> None:
        super().__init__(path, ttl_seconds=CACHE_DAYS * 86400)
        self.tool: str = tool
        self.audit: Audit | None = audit

    def get(self, key: str) -> str | None:
        value: str | None = super().get(key)
        if self.audit:
            self.audit.count(self.tool + (".hit" if value is not None else ".miss"))
        return value


class ObservedTool(Tool):
    """Apply the evaluation policy after raw cache lookup or retrieval."""

    def __init__(self, tool: Tool, audit: Audit) -> None:
        self.tool: Tool = tool
        self.audit: Audit = audit

    @property
    def definition(self) -> ToolDefinition:
        return self.tool.definition

    def execute(self, **kwargs: Any) -> str:
        raw: Any = self.tool.execute(**kwargs)
        return self.audit.observe(
            self.definition.name, raw, CURRENT_TASK.get(), kwargs.get("url", "")
        )


def replay(directory: Path, audit: Audit) -> Record:
    """Apply current rules to saved observations without making network calls.

    Args:
        directory: Run folder containing traces.json.
        audit: Destination policy and audit writer.

    Returns:
        Counts of actual calls and matches, without estimating new answers.
    """
    traces: Record = json.loads((directory / "traces.json").read_text(encoding="utf8"))
    trace: Record
    event: Record
    message: Record
    calls: dict[str, Record]
    call: Record
    index: int
    tool: str
    value: str | None
    for trace in traces["traces"]:
        calls = {}
        for index, event in enumerate(trace.get("events") or [], 1):
            message = event["message"]
            if message["type"] == "tool_call":
                calls[message["call_id"]] = message
                audit.count(message["name"] + ".calls")
            elif message["type"] == "tool_result":
                call = calls[message["call_id"]]
                tool = call["name"]
                value = message["outcome"].get("value")
                if tool in WEB_TOOLS and value is not None:
                    audit.observe(
                        tool,
                        value,
                        trace["task_id"],
                        call["arguments"].get("url", ""),
                        index,
                    )
    return {"run_id": traces["run_id"], **audit.summary()}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--audit", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.audit:
        args.audit.touch(exist_ok=False)
    print(json.dumps(replay(args.directory, Audit("controlled", args.audit)), indent=2))


if __name__ == "__main__":
    main()
