"""Offline observation and paired baseline tests."""

import io
import json
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from evals.__main__ import main
from evals.agent_factory import create_agent
from evals.behaviour import BASE, read_csv
from evals.compare_web import compare, load_arm
from evals.gaia import GaiaTask
from evals.observations import Audit, EvaluationCache, ObservedTool, reason, replay

from agent_harness.core.messages import ModelMessage, ToolCall
from agent_harness.library.result import Ok
from agent_harness.llm import ModelResponse, StopReason
from agent_harness.tools import WebSearchTool


class ObservationTests(unittest.TestCase):
    def test_isolate_results_and_leave_query_alone(self) -> None:
        safe: dict[str, str] = {
            "title": "Gaia mission",
            "url": "https://github.com/esa/stars",
            "content": "Star catalogue",
        }
        self.assertIsNone(reason(safe, "id-123"))
        unsafe: str
        for unsafe in (
            "GAIA [ref] benchmark",
            "id-123",
            '"Final answer": "secret"',
            "https://example.org/GAIA%20validation",
            "Mock analyzing YouTube",
        ):
            raw: str = json.dumps(
                {"query": "GAIA benchmark", "results": [safe, {"content": unsafe}]}
            )
            audit: Audit = Audit("controlled")
            result: str = audit.observe("exa_search", raw, "id-123")
            self.assertEqual(json.loads(result)["results"], [safe])
            self.assertEqual(audit.counts["blocked"], 1)
            self.assertEqual(
                Audit("unrestricted").observe("exa_search", raw, "id-123"), raw
            )

    def test_cached_search_is_unfiltered_even_if_controlled_runs_first(self) -> None:
        directory: str
        raw: str = json.dumps(
            {
                "query": "gaia",
                "results": [
                    {
                        "title": "Leak",
                        "url": "https://example.org/page",
                        "content": "GAIA benchmark secret",
                    }
                ],
            }
        )
        search: Mock
        with (
            TemporaryDirectory() as directory,
            patch(
                "agent_harness.tools.web_search.WebSearchTool._search_tavily",
                return_value=raw,
            ) as search,
        ):
            mode: str
            for mode in ("controlled", "unrestricted"):
                audit: Audit = Audit(mode)
                cache: EvaluationCache = EvaluationCache(
                    Path(directory) / "cache", "web_search", audit
                )
                self.assertEqual(cache.ttl_seconds, 30 * 86400)
                tool: ObservedTool = ObservedTool(WebSearchTool(cache=cache), audit)
                self.assertEqual(
                    "secret" in tool.execute(query="gaia"), mode == "unrestricted"
                )
                self.assertEqual(
                    audit.counts["web_search.hit"], int(mode == "unrestricted")
                )
            search.assert_called_once()

    def test_live_policy_and_replay_match(self) -> None:
        key: str = next(iter(read_csv(BASE / "level_1.csv")))
        task: GaiaTask = GaiaTask(key, "Question", 1, "4", "", "", None)
        folder: str
        send: Mock
        with (
            TemporaryDirectory() as folder,
            patch("evals.__main__.load_non_visual_tasks", return_value=[task]),
            patch(
                "agent_harness.tools.web_search.WebSearchTool._search_tavily",
                return_value=json.dumps(
                    {
                        "query": "example",
                        "results": [
                            {
                                "url": "https://example.org",
                                "title": "secret",
                                "content": key,
                            }
                        ],
                    }
                ),
            ) as send,
        ):
            root: Path = Path(folder)
            mode: str
            arms: list[dict[str, Any]] = []
            for mode in ("unrestricted", "controlled"):
                client: AsyncMock = AsyncMock()
                client.__aenter__.return_value = client
                client.generate.side_effect = [
                    Ok(
                        ModelResponse(
                            StopReason.TOOL_CALL,
                            [ToolCall("call", "web_search", {"query": "example"})],
                        )
                    ),
                    Ok(
                        ModelResponse(
                            StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")]
                        )
                    ),
                ]
                args: list[str] = [
                    "evals",
                    "--non-visual",
                    "--model",
                    "test/model",
                    "--web-mode",
                    mode,
                    "--output-dir",
                    str(root / mode),
                ]
                with (
                    patch("sys.argv", args),
                    patch(
                        "evals.__main__.create_agent",
                        partial(create_agent, web_search_cache_path=root / "cache"),
                    ),
                    patch(
                        "evals.agent_factory._create_model_client", return_value=client
                    ),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as exit_result,
                ):
                    main()
                self.assertEqual(exit_result.exception.code, 0)
                run: Path = next((root / mode).glob("*/results.json")).parent
                self.assertEqual(
                    "secret" in (run / "traces.json").read_text(encoding="utf8"),
                    mode == "unrestricted",
                )
                audit: Path = next((root / mode).glob("checkpoints-*/web-audit.jsonl"))
                self.assertEqual(
                    json.loads(audit.read_text(encoding="utf8"))["task_id"], key
                )
                arms.append(load_arm(run, mode, None))
                check: Audit = Audit("controlled")
                replay(run, check)
                self.assertEqual(check.counts["blocked"], int(mode == "unrestricted"))
            send.assert_called_once()
            self.assertEqual(arms[1]["web_audit"]["counts"]["web_search.hit"], 1)
            self.assertEqual(
                compare(*arms)["transitions"], {"correct -> correct": [key]}
            )
            arms[1]["configuration"]["model"] = "different"
            with self.assertRaises(ValueError):
                compare(*arms)
