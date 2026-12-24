"""Dataset selection excludes attachments before applying the question limit."""

import unittest
from unittest.mock import patch

from evals.behaviour import BASE, read_csv
from evals.gaia import (
    GaiaTask,
    load_audio_tasks,
    load_image_tasks,
    load_non_visual_tasks,
    load_spreadsheet_tasks,
    load_tasks,
    load_video_tasks,
    load_web_visual_tasks,
)


class GaiaLoaderTests(unittest.TestCase):
    def test_non_visual_cohort_and_limit(self) -> None:
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {"task_id": key, "Question": "Q", "Level": "1"} for key in tags
        ]
        rows[7]["file_path"] = "2023/validation/example.docx"
        excluded: set[int] = {5, 14, 17, 22, 27, 31, 34, 44, 45}
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch("evals.gaia.try_to_load_from_cache", return_value="local.docx"),
        ):
            tasks: list[GaiaTask] = load_non_visual_tasks()
            self.assertEqual(len(tasks), 44)
            self.assertEqual(
                [int(tags[t.task_id]["number"]) for t in tasks],
                sorted(set(range(1, 54)) - excluded),
            )
            self.assertEqual(tasks[6].file_path, "local.docx")
            self.assertEqual(load_non_visual_tasks(5), tasks[:5])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "IDs"):
                load_non_visual_tasks()

    def test_filter_checks_both_attachment_fields_before_top_n(self):
        rows = [
            {"task_id": "file-name", "file_name": "question.docx"},
            {"task_id": "first"},
            {"task_id": "file-path", "file_path": "2023/validation/question.xlsx"},
            {"task_id": "second", "file_name": "", "file_path": ""},
            {"task_id": "third"},
        ]
        rows = [{"Question": "Question?", "Level": "1", **row} for row in rows]
        with patch("evals.gaia.load_dataset", return_value=rows):
            tasks = load_tasks(top_n=2, include_attachments=False)
            self.assertEqual([task.task_id for task in tasks], ["first", "second"])
            tasks = load_tasks(top_n=2)
            self.assertEqual([task.task_id for task in tasks], ["file-name", "first"])

    def test_all_attachment_rows_produce_empty_selection(self):
        with patch("evals.gaia.load_dataset", return_value=[{"file_name": "file.pdf"}]):
            self.assertEqual(load_tasks(top_n=10, include_attachments=False), [])

    def test_spreadsheet_cohort_selects_visual_level_1_xlsx_tasks(self) -> None:
        """Select only Q10 and Q28 from Level 1 tags and resolve cached paths."""
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {
                "task_id": key,
                "Question": "Q",
                "Level": "1",
                "file_path": f"2023/validation/{key}.xlsx",
            }
            for key in tags
        ]
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch(
                "evals.gaia.try_to_load_from_cache",
                side_effect=lambda _repo, path, repo_type="dataset": f"cached/{path}",
            ),
        ):
            tasks: list[GaiaTask] = load_spreadsheet_tasks()
            self.assertEqual(len(tasks), 2)
            self.assertEqual([int(tags[t.task_id]["number"]) for t in tasks], [10, 28])
            self.assertEqual(
                tasks[0].file_path,
                f"cached/2023/validation/{tasks[0].task_id}.xlsx",
            )
            self.assertEqual(load_spreadsheet_tasks(1), tasks[:1])
            self.assertEqual(load_spreadsheet_tasks(0), [])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "IDs"):
                load_spreadsheet_tasks()

        with self.assertRaisesRegex(ValueError, "top_n"):
            load_spreadsheet_tasks(-1)

    def test_web_visual_cohort_selects_q14_and_q44(self) -> None:
        """Select only Q14 and Q44 from Level 1 capability tags."""
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {"task_id": key, "Question": "Q", "Level": "1"} for key in tags
        ]
        with patch("evals.gaia.load_dataset", return_value=rows):
            tasks: list[GaiaTask] = load_web_visual_tasks()
            self.assertEqual(len(tasks), 2)
            self.assertEqual([int(tags[t.task_id]["number"]) for t in tasks], [14, 44])
            self.assertEqual(load_web_visual_tasks(1), tasks[:1])
            self.assertEqual(load_web_visual_tasks(0), [])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "IDs"):
                load_web_visual_tasks()

        with self.assertRaisesRegex(ValueError, "top_n"):
            load_web_visual_tasks(-1)

    def test_image_cohort_selects_q17_and_q22(self) -> None:
        """Select only Q17 and Q22 from Level 1 tags and resolve cached paths."""
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {
                "task_id": key,
                "Question": "Q",
                "Level": "1",
                "file_path": f"2023/validation/{key}.png",
            }
            for key in tags
        ]
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch(
                "evals.gaia.try_to_load_from_cache",
                side_effect=lambda _repo, path, repo_type="dataset": f"cached/{path}",
            ),
        ):
            tasks: list[GaiaTask] = load_image_tasks()
            self.assertEqual(len(tasks), 2)
            self.assertEqual([int(tags[t.task_id]["number"]) for t in tasks], [17, 22])
            self.assertEqual(
                tasks[0].file_path,
                f"cached/2023/validation/{tasks[0].task_id}.png",
            )
            self.assertEqual(load_image_tasks(1), tasks[:1])
            self.assertEqual(load_image_tasks(0), [])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "IDs"):
                load_image_tasks()

        with self.assertRaisesRegex(ValueError, "top_n"):
            load_image_tasks(-1)

    def test_audio_cohort_selects_level_1_and_level_2_audio_tasks(self) -> None:
        """Select L1 Q31/Q45 and L2 audio attachments with resolved cache paths."""
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        l1_rows: list[dict[str, str]] = [
            {
                "task_id": key,
                "Question": "Q",
                "Level": "1",
                "file_name": f"{key}.mp3",
                "file_path": f"2023/validation/{key}.mp3",
            }
            for key in tags
        ]
        l2_rows: list[dict[str, str]] = [
            {
                "task_id": "l2-xlsx",
                "Question": "Q",
                "Level": "2",
                "file_name": "sheet.xlsx",
                "file_path": "2023/validation/sheet.xlsx",
            },
            {
                "task_id": "l2-audio",
                "Question": "Q",
                "Level": "2",
                "file_name": "l2-audio.mp3",
                "file_path": "2023/validation/l2-audio.mp3",
            },
        ]

        def fake_load_dataset(
            _repo: str, config: str, split: str
        ) -> list[dict[str, str]]:
            if config == "2023_level1":
                return l1_rows
            if config == "2023_level2":
                return l2_rows
            raise AssertionError(f"Unexpected config: {config}")

        with (
            patch("evals.gaia.load_dataset", side_effect=fake_load_dataset),
            patch(
                "evals.gaia.try_to_load_from_cache",
                side_effect=lambda _repo, path, repo_type="dataset": f"cached/{path}",
            ),
        ):
            tasks: list[GaiaTask] = load_audio_tasks()
            self.assertEqual(len(tasks), 3)
            self.assertEqual(
                [int(tags[t.task_id]["number"]) for t in tasks[:2]], [31, 45]
            )
            self.assertEqual(tasks[2].task_id, "l2-audio")
            self.assertEqual(tasks[2].file_path, "cached/2023/validation/l2-audio.mp3")
            self.assertEqual(load_audio_tasks(2), tasks[:2])
            self.assertEqual(load_audio_tasks(0), [])

        with self.assertRaisesRegex(ValueError, "top_n"):
            load_audio_tasks(-1)

    def test_video_cohort_selects_q5_q27_and_q34(self) -> None:
        """Select only Q5, Q27, and Q34 from Level 1 capability tags."""
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {"task_id": key, "Question": "Q", "Level": "1"} for key in tags
        ]
        with patch("evals.gaia.load_dataset", return_value=rows):
            tasks: list[GaiaTask] = load_video_tasks()
            self.assertEqual(len(tasks), 3)
            self.assertEqual(
                [int(tags[t.task_id]["number"]) for t in tasks], [5, 27, 34]
            )
            self.assertEqual(load_video_tasks(2), tasks[:2])
            self.assertEqual(load_video_tasks(0), [])
            rows.pop()
            with self.assertRaisesRegex(ValueError, "IDs"):
                load_video_tasks()

        with self.assertRaisesRegex(ValueError, "top_n"):
            load_video_tasks(-1)
