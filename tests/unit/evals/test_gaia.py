"""Dataset selection excludes attachments before applying the question limit."""

import unittest
from unittest.mock import patch

from evals.gaia import load_tasks


class GaiaLoaderTests(unittest.TestCase):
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
