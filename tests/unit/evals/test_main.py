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
from evals.prompts import (
    B04_PREFIX,
    B09_PREFIX,
    CODE_TODO_PREFIX,
    DELEGATOR_PREFIX,
    GAIA_PROMPT,
)

from agent_harness.agent.messages import ModelMessage
from agent_harness.library.result import Err, Ok
from agent_harness.llm import ModelRequest, ModelResponse, StopReason


class EvalsCliTests(unittest.TestCase):
    def test_sandbox_experiment_prompts_and_tools(self) -> None:
        task: GaiaTask = GaiaTask("id", "Add two and two.", 1, "4", "", "", None)
        prompts: dict[str, str] = {}
        flag: str
        directory: str
        for flag in ("--b03", "--b04", "--b09"):
            client: AsyncMock = AsyncMock()
            client.__aenter__.return_value = client
            client.generate.return_value = Ok(
                ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 4")])
            )
            with (
                TemporaryDirectory() as directory,
                patch.dict(
                    os.environ, {"MODEL_PROVIDER": "auto", "TAVILY_API_KEY": "test"}
                ),
                patch("sys.argv", ["evals", flag, "--output-dir", directory]),
                patch("evals.__main__.load_non_visual_tasks", return_value=[task]),
                patch(
                    "evals.agent_factory.HuggingFaceModelClient", return_value=client
                ),
                redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as exit_result:
                    main()
                self.assertEqual(exit_result.exception.code, 0)
                request: ModelRequest = client.generate.await_args.args[0]
                prompts[flag] = request.instructions
                self.assertEqual(request.messages[0].content, task.question)
                self.assertEqual(
                    [t.name for t in request.tools],
                    ["run_python"] if flag == "--b09" else ["web_search", "run_python"],
                )
                report: Path = next(Path(directory).glob("*/results.json"))
                self.assertEqual(
                    json.loads(report.read_text(encoding="utf-8"))["metadata"][
                        "instructions"
                    ],
                    request.instructions,
                )
        self.assertTrue(prompts["--b03"].startswith(GAIA_PROMPT))
        self.assertEqual(prompts["--b04"], B04_PREFIX + "\n\n" + prompts["--b03"])
        self.assertEqual(prompts["--b09"], B09_PREFIX + "\n\n" + prompts["--b03"])

    def test_non_visual_defaults(self) -> None:
        runner: AsyncMock
        with (
            patch("sys.argv", ["evals"]),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertTrue(runner.await_args.args[0].non_visual)
        self.assertIsNone(runner.await_args.args[0].top_n)
        self.assertEqual(runner.await_args.args[0].web_mode, "controlled")
        self.assertEqual(
            runner.await_args.args[0].tools,
            ["math", "web_search", "web_browse", "file_reader"],
        )

    def test_explicit_mixed_cohort_and_unrestricted_mode(self) -> None:
        runner: AsyncMock
        with (
            patch(
                "sys.argv", ["evals", "--all-modalities", "--web-mode", "unrestricted"]
            ),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertFalse(runner.await_args.args[0].non_visual)
        self.assertEqual(runner.await_args.args[0].web_mode, "unrestricted")
        self.assertEqual(runner.await_args.args[0].top_n, 5)

    def test_non_visual_rejects_incompatible_filters(self) -> None:
        flags: list[str]
        for flags in (["--level", "2"], ["--exclude-attachments"]):
            with (
                patch("sys.argv", ["evals", "--non-visual", *flags]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 2)

    def test_exa_search_option_reaches_runner(self) -> None:
        runner: AsyncMock
        with (
            patch("sys.argv", ["evals", "--tools", "math", "exa_search"]),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(runner.await_args.args[0].tools, ["math", "exa_search"])

    def test_entry_point_uses_explicit_model_without_environment_model(self):
        task = GaiaTask.from_row(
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
                client = AsyncMock()
                client.__aenter__.return_value = client
                client.generate.return_value = response
                output = io.StringIO()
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
                report_path = next(Path(output_dir).glob("*/results.json"))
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

    def test_zero_top_n_fails_before_loading_tasks(self):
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

    def test_spreadsheets_cli_defaults_and_level_validation(self) -> None:
        """Select Level 1 visual spreadsheet tasks and reject non-Level-1 flags."""
        runner: AsyncMock
        with (
            patch("sys.argv", ["evals", "--spreadsheets"]),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 0)
        parsed = runner.await_args.args[0]
        self.assertTrue(parsed.spreadsheets)
        self.assertFalse(parsed.non_visual)
        self.assertEqual(parsed.level, 1)
        self.assertIsNone(parsed.top_n)
        self.assertEqual(
            parsed.tools,
            ["math", "web_search", "web_browse", "file_reader"],
        )

        with (
            patch("sys.argv", ["evals", "--spreadsheets", "--level", "2"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 2)

    def test_spreadsheets_runs_loader_and_records_metadata(self) -> None:
        """Run --spreadsheets end-to-end against mocked model and loader."""
        task: GaiaTask = GaiaTask(
            "5cfb274c-0207-4aa7-9575-6ac0bd95d9b2",
            "Can Earl walk through every green plot without backtracking?",
            1,
            "No",
            "",
            "",
            None,
        )
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: No")])
        )
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ, {"MODEL_PROVIDER": "auto", "TAVILY_API_KEY": "test"}
            ),
            patch(
                "sys.argv",
                ["evals", "--spreadsheets", "--b04", "--output-dir", directory],
            ),
            patch(
                "evals.__main__.load_spreadsheet_tasks", return_value=[task]
            ) as loader,
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            loader.assert_called_once_with(None)
            report_path: Path = next(Path(directory).glob("*/results.json"))
            report: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )
            metadata: dict[str, object] = report["metadata"]  # type: ignore[assignment]
            self.assertTrue(metadata["spreadsheets"])
            self.assertFalse(metadata["non_visual"])
            self.assertEqual(metadata["level"], 1)

    def test_web_visual_cli_defaults_and_level_validation(self) -> None:
        """Select Level 1 web-visual tasks and reject non-Level-1 flags."""
        runner: AsyncMock
        with (
            patch("sys.argv", ["evals", "--web-visual"]),
            patch(
                "evals.__main__.run", new_callable=AsyncMock, return_value=0
            ) as runner,
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 0)
        parsed = runner.await_args.args[0]
        self.assertTrue(parsed.web_visual)
        self.assertFalse(parsed.non_visual)
        self.assertFalse(parsed.spreadsheets)
        self.assertEqual(parsed.level, 1)
        self.assertIsNone(parsed.top_n)

        with (
            patch("sys.argv", ["evals", "--web-visual", "--level", "2"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 2)

    def test_images_and_with_vision_cli_wiring(self) -> None:
        """Select Q17/Q22 with --images and attach media_reader via --with-vision."""
        task: GaiaTask = GaiaTask(
            "cca530fc-4052-43b2-b130-b30968d8aa44",
            "Review the chess position.",
            1,
            "Rd5",
            "",
            "",
            None,
        )
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: Rd5")])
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
                    "--images",
                    "--b04",
                    "--with-vision",
                    "--output-dir",
                    directory,
                ],
            ),
            patch("evals.__main__.load_image_tasks", return_value=[task]) as loader,
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            loader.assert_called_once_with(None)
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["web_search", "run_python", "media_reader"],
            )
            report_path: Path = next(Path(directory).glob("*/results.json"))
            report: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )
            metadata: dict[str, object] = report["metadata"]  # type: ignore[assignment]
            self.assertTrue(metadata["images"])
            self.assertTrue(metadata["with_vision"])
            self.assertFalse(metadata["non_visual"])

        with (
            patch("sys.argv", ["evals", "--b09", "--with-vision"]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as raised,
        ):
            main()
        self.assertEqual(raised.exception.code, 2)

    def test_vision_model_uses_separate_openai_client(self) -> None:
        """Pass --vision-model to a dedicated OpenAI client for media_reader."""
        task: GaiaTask = GaiaTask(
            "cca530fc-4052-43b2-b130-b30968d8aa44",
            "Review the chess position.",
            1,
            "Rd5",
            "",
            "",
            None,
        )
        main_client: AsyncMock = AsyncMock()
        main_client.__aenter__.return_value = main_client
        main_client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: Rd5")])
        )
        vision_client: AsyncMock = AsyncMock()
        vision_client.__aenter__.return_value = vision_client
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
                    "--images",
                    "--b04",
                    "--vision-model",
                    "gpt-5",
                    "--output-dir",
                    directory,
                ],
            ),
            patch("evals.__main__.load_image_tasks", return_value=[task]),
            patch(
                "evals.agent_factory.HuggingFaceModelClient", return_value=main_client
            ),
            patch(
                "evals.agent_factory.OpenAIModelClient", return_value=vision_client
            ) as openai_cls,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            openai_cls.assert_called_once()
            self.assertEqual(openai_cls.call_args.kwargs["model"], "gpt-5")
            vision_client.__aexit__.assert_awaited_once()
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertEqual(metadata["vision_model"], "gpt-5")
            self.assertEqual(metadata["vision_provider"], "openai")

    def test_with_todo_enables_tool_and_prepends_prompt(self) -> None:
        """Attach todo tool and prepend TODO_PREFIX when --with-todo is passed."""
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
                ["evals", "--b04", "--with-todo", "--output-dir", directory],
            ),
            patch("evals.__main__.load_non_visual_tasks", return_value=[task]),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["web_search", "run_python", "todo"],
            )
            self.assertTrue(request.instructions.startswith(CODE_TODO_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["with_todo"])

    def test_audio_cohort_uses_openai_gpt54_mini_and_audio_tools(self) -> None:
        """Run audio tasks with run_python, todo, audio_transcriber on gpt-5.4-mini."""
        task: GaiaTask = GaiaTask(
            "99c9cc74-fdc8-46c6-8f8d-3ce2d3bfeea3",
            "List the pie filling ingredients.",
            1,
            "strawberries, sugar",
            "",
            "",
            None,
        )
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(
                StopReason.COMPLETED,
                [ModelMessage("FINAL ANSWER: strawberries, sugar")],
            )
        )
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {"MODEL_PROVIDER": "auto", "OPENAI_API_KEY": "sk-test"},
            ),
            patch("sys.argv", ["evals", "--audio", "--output-dir", directory]),
            patch("evals.__main__.load_audio_tasks", return_value=[task]) as loader,
            patch(
                "evals.agent_factory.OpenAIModelClient", return_value=client
            ) as openai_cls,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            loader.assert_called_once_with(None)
            openai_cls.assert_called_once()
            self.assertEqual(openai_cls.call_args.kwargs["model"], "gpt-5.4-mini")
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["run_python", "todo", "audio_transcriber"],
            )
            self.assertTrue(request.instructions.startswith(CODE_TODO_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["audio"])
            self.assertFalse(metadata["non_visual"])
            self.assertEqual(metadata["model"], "gpt-5.4-mini")
            self.assertEqual(metadata["provider"], "openai")
            self.assertEqual(
                metadata["tools"], ["run_python", "todo", "audio_transcriber"]
            )

    def test_video_cohort_uses_openai_gpt54_mini_and_video_tools(self) -> None:
        """Run video tasks with web_search, run_python, todo, video_reader."""
        task: GaiaTask = GaiaTask(
            "a1e91b78-d3d8-4675-bb8d-62741b4b68a6",
            "Count simultaneous bird species.",
            1,
            "3",
            "",
            "",
            None,
        )
        client: AsyncMock = AsyncMock()
        client.__aenter__.return_value = client
        client.generate.return_value = Ok(
            ModelResponse(StopReason.COMPLETED, [ModelMessage("FINAL ANSWER: 3")])
        )
        directory: str
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                os.environ,
                {
                    "MODEL_PROVIDER": "auto",
                    "OPENAI_API_KEY": "sk-test",
                    "TAVILY_API_KEY": "tvly-test",
                },
            ),
            patch("sys.argv", ["evals", "--video", "--output-dir", directory]),
            patch("evals.__main__.load_video_tasks", return_value=[task]) as loader,
            patch(
                "evals.agent_factory.OpenAIModelClient", return_value=client
            ) as openai_cls,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            loader.assert_called_once_with(None)
            openai_cls.assert_called_once()
            self.assertEqual(openai_cls.call_args.kwargs["model"], "gpt-5.4-mini")
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["web_search", "run_python", "todo", "video_reader"],
            )
            self.assertTrue(request.instructions.startswith(CODE_TODO_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["video"])
            self.assertFalse(metadata["non_visual"])
            self.assertEqual(metadata["model"], "gpt-5.4-mini")
            self.assertEqual(metadata["provider"], "openai")
            self.assertEqual(
                metadata["tools"],
                ["web_search", "run_python", "todo", "video_reader"],
            )

    def test_delegate_preset_wires_delegator_prompt_and_tools(self) -> None:
        """Wire --delegate with DELEGATOR_PREFIX, todo, and delegate_code."""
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
                    "--worker-max-iterations",
                    "6",
                    "--output-dir",
                    directory,
                ],
            ),
            patch("evals.__main__.load_non_visual_tasks", return_value=[task]),
            patch("evals.agent_factory.HuggingFaceModelClient", return_value=client),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                main()
            self.assertEqual(exit_result.exception.code, 0)
            request: ModelRequest = client.generate.await_args.args[0]
            self.assertEqual(
                [t.name for t in request.tools],
                ["todo", "delegate_code"],
            )
            self.assertTrue(request.instructions.startswith(DELEGATOR_PREFIX))
            report_path: Path = next(Path(directory).glob("*/results.json"))
            metadata: dict[str, object] = json.loads(
                report_path.read_text(encoding="utf-8")
            )["metadata"]
            self.assertTrue(metadata["delegate"])
            self.assertEqual(metadata["worker_max_iterations"], 6)
