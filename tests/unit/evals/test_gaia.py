"""Dataset selection filters attachments and resolves cached attachment paths."""

import unittest
from unittest.mock import patch

from evals.gaia import GaiaTask, load_tasks


class GaiaLoaderTests(unittest.TestCase):
    """Verify GAIA dataset filtering, limits, and cache path resolution."""

    def test_filter_checks_both_attachment_fields_before_top_n(self) -> None:
        rows: list[dict[str, str]] = [
            {"task_id": "file-name", "file_name": "question.docx"},
            {"task_id": "first"},
            {"task_id": "file-path", "file_path": "2023/validation/question.xlsx"},
            {"task_id": "second", "file_name": "", "file_path": ""},
            {"task_id": "third"},
        ]
        rows = [{"Question": "Question?", "Level": "1", **row} for row in rows]
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch("evals.gaia.try_to_load_from_cache", return_value=None),
        ):
            tasks: list[GaiaTask] = load_tasks(top_n=2, include_attachments=False)
            self.assertEqual([task.task_id for task in tasks], ["first", "second"])
            tasks = load_tasks(top_n=2)
            self.assertEqual([task.task_id for task in tasks], ["file-name", "first"])

    def test_resolves_cached_attachment_paths(self) -> None:
        rows: list[dict[str, str]] = [
            {
                "task_id": "with-file",
                "Question": "Inspect the file.",
                "Level": "1",
                "file_name": "example.docx",
                "file_path": "2023/validation/example.docx",
            }
        ]
        with (
            patch("evals.gaia.load_dataset", return_value=rows),
            patch("evals.gaia.try_to_load_from_cache", return_value="local.docx"),
        ):
            tasks: list[GaiaTask] = load_tasks(level=1, top_n=1)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].file_path, "local.docx")

    def test_all_attachment_rows_produce_empty_selection(self) -> None:
        with patch("evals.gaia.load_dataset", return_value=[{"file_name": "file.pdf"}]):
            self.assertEqual(load_tasks(top_n=10, include_attachments=False), [])

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_tasks(level=4)
        with self.assertRaises(ValueError):
            load_tasks(split="train")
        with self.assertRaises(ValueError):
            load_tasks(top_n=-1)
        self.assertEqual(load_tasks(top_n=0), [])
