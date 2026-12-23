"""Dataset selection excludes attachments before applying the question limit."""

import unittest
from unittest.mock import patch

from evals.behaviour import BASE, read_csv
from evals.gaia import GaiaTask, load_non_visual_tasks, load_tasks


class GaiaLoaderTests(unittest.TestCase):
    def test_non_visual_cohort_and_limit(self) -> None:
        tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
        rows: list[dict[str, str]] = [
            {"task_id": key, "Question": "Q", "Level": "1"} for key in tags
        ]
        rows[7]["file_path"] = "2023/validation/example.docx"
        excluded: set[int] = {5, 10, 14, 17, 22, 27, 28, 31, 34, 44, 45}
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch("evals.gaia.try_to_load_from_cache", return_value="local.docx"),
        ):
            tasks: list[GaiaTask] = load_non_visual_tasks()
            self.assertEqual(len(tasks), 42)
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
