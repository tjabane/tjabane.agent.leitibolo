"""DeepEval grading policies for GAIA responses."""

from typing import Any

from deepeval.metrics import BaseMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from .scoring import SCORER_VERSION
from .scoring import extract_final_answer as extract_final_answer
from .scoring import score_answer as score_answer


class AnswerMatchMetric(BaseMetric):
    """Deterministic baseline; no judge model or additional API key required."""

    def __init__(self) -> None:
        self.threshold: float = 1.0
        self.async_mode: bool = False

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        if test_case.expected_output is None:
            raise ValueError("Answer matching requires an expected output.")
        answer: str = extract_final_answer(test_case.actual_output)
        self.success = score_answer(answer, test_case.expected_output)
        self.score = float(self.success)
        self.reason = (
            f"Final answer matches the reference under {SCORER_VERSION}."
            if self.success
            else f"Final answer differs from the reference under {SCORER_VERSION}."
        )
        return self.score

    async def a_measure(
        self, test_case: LLMTestCase, *args: Any, **kwargs: Any
    ) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success is True

    @property
    def __name__(self) -> str:
        return "Answer Match"


def semantic_correctness(model: str) -> GEval:
    """Grade meaning separately from the deterministic answer match."""
    return GEval(
        name="Semantic Correctness",
        model=model,
        threshold=0.5,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        criteria=(
            "Assess whether the response answers the question with the same factual "
            "meaning as the reference. Ignore differences in capitalization and "
            "formatting. Accept equivalent quantities expressed in different units "
            "when the response and question make the conversion unambiguous (for "
            "example 17000 hours and 17 thousand hours). Do not accept arbitrary "
            "numeric scaling, incorrect calculations, contradictions, or unsupported "
            "answers. Evaluate correctness independently of output-format compliance."
        ),
    )
