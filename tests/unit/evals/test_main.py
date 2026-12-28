"""Run the evaluation entry point without external services."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from evals.__main__ import main
from evals.gaia import GaiaTask
from evals.prompts import CODE_TODO_PREFIX, DELEGATOR_PREFIX

from agent_harness.core.messages import ModelMessage
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelRequest, ModelResponse, StopReason


class EvalsCliTests(unittest.TestCase):
    """Verify CLI parsing, wiring, exit codes, and report output."""

    def test_default_cli_arguments(self) -> None:
        runner: AsyncMock
        with (
            patch("sys.argv", ["evals"]),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit),
        ):
            main()
        parsed = runner.await_args.args[0]
        self.assertEqual(parsed.level, 1)
        self.assertIsNone(parsed.top_n)
        self.assertEqual(parsed.sandbox, "local")
        self.assertEqual(parsed.tools, ["web_search", "run_python"])

    def test_entry_point_uses_explicit_model_without_environment_model(self) -> None:
        task: GaiaTask = GaiaTask.from_row(
            {
                "task_id": "test",
                "Question": "Add two and two.",
                "Level": "1",
                "Final answer": "4",
            }
        )
        for response, status, code in (
            (Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("4")])), "PASS", 0),
            (Ok(ModelResponse(StopReason.COMPLETED, [ModelMessage("5")])), "FAIL", 1),
            (Err("Model unavailable"), "ERROR", 1),
        ):
            with self.subTest(status=status), TemporaryDirectory() as output_dir:
                client: AsyncMock = AsyncMock()
                client.__aenter__.return_value = client
                client.generate.return_value = response
                output: io.StringIO = io.StringIO()
                with (
                    patch.dict(
                        os.environ, {"USERPROFILE": str(Path.home())}, clear=True
                    ),
                    patch(
                        "sys.argv",
                        [
                            "evals",
                            "--model",
                            "test/model",
                            "--top-n",
                            "1",
                            "--exclude-attachments",
                            "--tools",
                            "--output-dir",
                            output_dir,
                        ],
                    ),
                    patch("evals.__main__.load_tasks", return_value=[task]) as load,
                    patch(
                        "evals.agent_factory.HuggingFaceModelClient",
                        return_value=client,
                    ) as factory,
                    redirect_stdout(output),
                    self.assertRaises(SystemExit) as exit_result,
                ):
                    main()
                report_path: Path = next(Path(output_dir).glob("*/results.json"))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(report["metadata"]["model"], "test/model")
                self.assertEqual(report["metadata"]["evaluation_framework"], "deepeval")
                self.assertEqual(report["summary"]["total"], 1)
                self.assertEqual(
                    report["results"][0]["correct"],
                    {"PASS": True, "FAIL": False, "ERROR": None}[status],
                )
                self.assertTrue((report_path.parent / "traces.json").is_file())
                if status != "ERROR":
                    metric = report["results"][0]["metrics"][0]
                    self.assertEqual(metric["name"], "Answer Match")
                    self.assertEqual(metric["success"], status == "PASS")
                    self.assertTrue(metric["reason"])
                self.assertEqual(exit_result.exception.code, code)
                self.assertIn(f"{status}: test", output.getvalue())
                load.assert_called_once_with(
                    level=1, top_n=1, include_attachments=False
                )
                self.assertEqual(factory.call_args.kwargs["model"], "test/model")
                factory.assert_called_once()
                client.generate.assert_awaited_once()
                client.__aexit__.assert_awaited_once()

    def test_zero_top_n_fails_before_loading_tasks(self) -> None:
        with (
            patch("sys.argv", ["evals", "--top-n", "0"]),
            patch("evals.__main__.load_tasks") as load,
            patch("sys.stderr", new_callable=io.StringIO),
            self.assertRaises(SystemExit) as exit_result,
        ):
            main()
        self.assertEqual(exit_result.exception.code, 2)
        load.assert_not_called()

    def test_invalid_concurrency_fails_before_loading_tasks(self) -> None:
        flag: str
        for flag in ("--concurrency", "--grading-concurrency"):
            with (
                self.subTest(flag=flag),
                patch("sys.argv", ["evals", flag, "0"]),
                patch("evals.__main__.load_tasks") as load,
                patch("sys.stderr", new_callable=io.StringIO),
                self.assertRaises(SystemExit) as exit_result,
            ):
                main()
            self.assertEqual(exit_result.exception.code, 2)
            load.assert_not_called()

    def test_with_media_and_with_todo_cli_wiring(self) -> None:
        task: GaiaTask = GaiaTask("id", "Add two and two.", 1, "4", "", "", None)
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")])
        )
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {
                    "MODEL_PROVIDER": "auto",
                    "TAVILY_API_KEY": "test",
                    "OPENAI_API_KEY": "sk-test",
                },
            ),
            patch(
                "sys.argv",
                [
                    "evals",
                    "--with-todo",
                    "--media-provider",
                    "openai",
                    "--media-model",
                    "gpt-5",
                    "--output-dir",
                    directory,
                ],
            ),
            patch("evals.__main__.load_tasks", return_value=[task]),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["web_search", "run_python", "media_reader", "todo", "think"],
            )
            self.assertTrue(request.instructions.startswith(CODE_TODO_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["with_todo"])
            self.assertTrue(metadata["with_media"])
            self.assertEqual(metadata["media_provider"], "openai")
            self.assertEqual(metadata["media_model"], "gpt-5")

    def test_delegate_preset_wires_delegator_prompt_and_tools(self) -> None:
        task: GaiaTask = GaiaTask("id", "Add two and two.", 1, "4", "", "", None)
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")])
        )
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ, {"MODEL_PROVIDER": "auto", "TAVILY_API_KEY": "test"}
            ),
            patch(
                "sys.argv",
                [
                    "evals",
                    "--delegate",
                    "--with-media",
                    "--worker-max-iterations",
                    "6",
                    "--output-dir",
                    directory,
                ],
            ),
            patch("evals.__main__.load_tasks", return_value=[task]),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["todo", "think", "delegate_code", "media_reader"],
            )
            self.assertTrue(request.instructions.startswith(DELEGATOR_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["delegate"])
            self.assertEqual(metadata["worker_max_iterations"], 6)

        with (
            patch("sys.argv", ["evals", "--delegate", "--tools", "todo"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 2)
