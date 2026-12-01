"""Regression cases for GAIA normalization and explicit answer extraction."""

import json
import unittest
from pathlib import Path
from typing import Any

from deepeval.test_case import LLMTestCase
from evals.metrics import AnswerMatchMetric
from evals.scoring import extract_final_answer, score_answer, scoring_metadata


class GaiaScoringTests(unittest.TestCase):
    """Cover numeric, ordered-list, and text policies independently."""

    def test_matches_frozen_official_scorer_corpus(self) -> None:
        fixture: dict[str, Any] = json.loads(
            (
                Path(__file__).resolve().parents[2]
                / "fixtures/gaia_scoring_parity.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            fixture["upstream_revision"], scoring_metadata()["gaia_scorer_revision"]
        )
        row: int
        prediction: str
        column: int
        reference: str
        for row, prediction in enumerate(fixture["predictions"]):
            for column, reference in enumerate(fixture["references"]):
                with self.subTest(prediction=prediction, reference=reference):
                    expected: bool = fixture["expected_rows"][row][column] == "1"
                    self.assertEqual(score_answer(prediction, reference), expected)

    def test_numeric_normalization_and_meaningful_differences(self) -> None:
        prediction: str
        reference: str
        expected: bool
        for prediction, reference, expected in (
            ("17.0", "17", True),
            ("1.7e1", "17", True),
            ("$1,000", "1000", True),
            ("50%", "50", True),
            ("-4", "4", False),
            ("1.7", "17", False),
            ("1 7", "17", False),
            ("1\u00a0000", "1000", False),
            ("17000", "17", False),
            ("17 hours", "17", False),
            ("0.30000000000000004", "0.3", False),
            ("", "0", False),
            ("-0.0", "0", True),
            ("not a number", "17", False),
        ):
            with self.subTest(prediction=prediction, reference=reference):
                self.assertEqual(score_answer(prediction, reference), expected)

    def test_nonfinite_numbers_cannot_pass(self) -> None:
        prediction: str
        reference: str
        for prediction, reference in (
            ("inf", "inf"),
            ("garbage", "inf"),
            ("nan", "nan"),
            ("1e309", "1e309"),
            ("1,inf", "1,inf"),
        ):
            with self.subTest(prediction=prediction, reference=reference):
                self.assertFalse(score_answer(prediction, reference))

    def test_text_punctuation_case_and_exact_scope(self) -> None:
        prediction: str
        reference: str
        expected: bool
        for prediction, reference, expected in (
            ("human-oriented", "Human Oriented", True),
            ("New\tYork", "new york", True),
            ("right", "Right", True),
            ("A \u2227 B", "a\u2227b", True),
            ("a\u2227b", "a\u2228b", False),
            ("strasse", "Straße", False),
            ("", "anything", False),
            ("", "?", False),
            (" ", "-", False),
            ("INT. THE CASTLE - DAY", "THE CASTLE", False),
            ("THE CASTLE", "THE CASTLE", True),
        ):
            with self.subTest(prediction=prediction, reference=reference):
                self.assertEqual(score_answer(prediction, reference), expected)

    def test_ordered_lists_preserve_element_types_and_text_punctuation(self) -> None:
        prediction: str
        reference: str
        expected: bool
        for prediction, reference, expected in (
            ("1.0,2.00", "1,2", True),
            ("1.0;2", "1,2", True),
            ("Paris;Berlin", "Paris,Berlin", True),
            ("a-b,c", "ab,c", False),
            ("A-B;c", "a-b,c", True),
            ("1,2", "2,1", False),
            ("1,2,3", "1,2", False),
            ("1,000,2", "1000,2", False),
            ("-1,2.0", "1,2", False),
            ("1 0,2", "10,2", False),
        ):
            with self.subTest(prediction=prediction, reference=reference):
                self.assertEqual(score_answer(prediction, reference), expected)


class ExtractionTests(unittest.TestCase):
    """Prevent prose mentions and code examples from replacing declared answers."""

    def test_supported_markers_and_balanced_presentation(self) -> None:
        response: str
        expected: str
        for response, expected in (
            ("FINAL ANSWER: 17", "17"),
            ("final answer : 17", "17"),
            ("Reasoning\nFINAL ANSWER: **17**", "17"),
            ("**FINAL ANSWER:** **17**", "17"),
            ("**FINAL ANSWER: 17**", "17"),
            ("**FINAL ANSWER**: 17", "17"),
            ("FINAL ANSWER:**17**", "17"),
            ("FINAL ANSWER: `17`", "17"),
            ("FINAL ANSWER: ```17```", "17"),
            ("```text\nFINAL ANSWER: 17\n```", "17"),
            ("```\n17\n```", "17"),
            (" **17** ", "17"),
            ("FINAL ANSWER: -1.7", "-1.7"),
            ("FINAL ANSWER: __Smith-Jones__", "Smith-Jones"),
            ("FINAL ANSWER: 1, 2, 3", "1, 2, 3"),
        ):
            with self.subTest(response=response):
                self.assertEqual(extract_final_answer(response), expected)

    def test_last_standalone_marker_and_empty_declarations(self) -> None:
        response: str
        expected: str
        for response, expected in (
            ("FINAL ANSWER: 3\nCorrection\nFINAL ANSWER: 4", "4"),
            ("FINAL ANSWER:\nExplanation follows.", ""),
            ("FINAL ANSWER: 17\nFINAL ANSWER:", ""),
            ("FINAL ANSWER: 17\nNote: use FINAL ANSWER: in future replies.", "17"),
            ("FINAL ANSWER: 17\n> FINAL ANSWER: 99", "17"),
            ("FINAL ANSWER: 17\n```text\nFINAL ANSWER: 99\n```", "17"),
            ("FINAL ANSWER: 17\n~~~\nFINAL ANSWER: 99\n~~~", "17"),
        ):
            with self.subTest(response=response):
                self.assertEqual(extract_final_answer(response), expected)

    def test_inline_prose_is_not_interpreted_as_a_marker(self) -> None:
        response: str = "The instructions say FINAL ANSWER: followed by a number."
        self.assertEqual(extract_final_answer(response), response)


class MetricPolicyTests(unittest.IsolatedAsyncioTestCase):
    """Keep the DeepEval adapter consistent with the pure policy."""

    async def test_adapter_uses_the_versioned_policy_in_both_modes(self) -> None:
        metric: AnswerMatchMetric = AnswerMatchMetric()
        case: LLMTestCase = LLMTestCase(
            input="Title?",
            actual_output="FINAL ANSWER: human-oriented",
            expected_output="Human Oriented",
        )
        self.assertEqual(metric.measure(case), 1.0)
        self.assertEqual(await metric.a_measure(case), 1.0)
        self.assertIn(scoring_metadata()["scorer"], metric.reason)
        self.assertTrue(metric.is_successful())
