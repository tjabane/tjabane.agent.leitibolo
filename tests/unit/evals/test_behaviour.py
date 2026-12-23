"""Test the evaluator-only behaviour reporting workflow."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evals.behaviour import (
    BASE,
    DIMENSIONS,
    Review,
    classify,
    outcome,
    read_csv,
    report,
)


class BehaviourTests(unittest.TestCase):
    def test_frozen_contamination_cohorts(self) -> None:
        tags: dict[str, Review] = read_csv(BASE / "level_1.csv")
        register: dict[str, Review] = read_csv(BASE / "contamination_v1.csv")
        self.assertEqual(len(register), 42)
        key: str
        row: Review
        clean: int = 0
        for key, row in register.items():
            self.assertEqual(row["number"], tags[key]["number"])
            before: bool = bool(int(row["B00_flags"]) or row["B00_who_events"])
            after: bool = bool(int(row["B01_flags"]) or row["B01_who_events"])
            self.assertEqual(row["cohort"], "risk" if before or after else "clean")
            self.assertEqual(
                row["recurrence"],
                {
                    (True, True): "both",
                    (True, False): "B00",
                    (False, True): "B01",
                    (False, False): "none",
                }[before, after],
            )
            clean += int(row["cohort"] == "clean")
        self.assertEqual(clean, 26)

    def test_review_precedence(self) -> None:
        cells: Review = dict.fromkeys(DIMENSIONS, "na::No opportunity")
        self.assertEqual(classify(cells, 1)[0], "unresolved")
        cells["progress"] = "pass:1:Advanced"
        self.assertEqual(classify(cells, 1)[0], "pass")
        del cells["verification"]
        self.assertEqual(classify(cells, 1)[0], "unresolved")
        cells["progress"] = "fail:1:Repeated work"
        self.assertEqual(classify(cells, 1)[0], "fail")
        with self.assertRaises(ValueError):
            classify(cells, 0)
        with self.assertRaises(ValueError):
            classify({"progress": "pass::No evidence"}, 2)

    def test_prioritise_errors(self) -> None:
        self.assertEqual(outcome({"correct": True, "error": "missing"}), "error")
        self.assertEqual(outcome({"grading_error": "judge"}), "grading_error")
        self.assertEqual(outcome({}), "unscored")
        self.assertEqual(outcome({"correct": False}), "wrong")

    def test_cohorts_and_run_identity(self) -> None:
        key: str = next(iter(read_csv(BASE / "level_1.csv")))
        row: dict = {"task": {"task_id": key}, "correct": True}
        cells: Review = dict.fromkeys(DIMENSIONS, "pass:1:Evidence")
        cells["run_id"] = "run"
        folder: str
        with TemporaryDirectory() as folder:
            path: Path = Path(folder)
            (path / "results.json").write_text(
                json.dumps({"run_id": "run", "results": [row]}), encoding="utf8"
            )
            self.assertIn("correct | unresolved", report(path, {}))
            self.assertIn("contamination_v1/risk | 1 | 1 |", report(path, {}))
            with self.assertRaises(ValueError):
                report(path, {key: cells})
            trace: dict = {"task_id": key, "events": [{"message": "example"}]}
            (path / "traces.json").write_text(
                json.dumps({"run_id": "run", "traces": [trace]}), encoding="utf8"
            )
            self.assertIn(
                "skills/calculate | 1 | 1 | 100.0% | 1 |", report(path, {key: cells})
            )
            cells["progress"] = "fail:1:Redundant"
            self.assertIn(
                "all | 1 | 1 | 100.0% | 0 | 0.0% | 1 |", report(path, {key: cells})
            )
            cells["run_id"] = "other"
            with self.assertRaises(ValueError):
                report(path, {key: cells})
