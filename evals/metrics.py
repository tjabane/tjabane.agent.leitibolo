"""DeepEval grading policies for GAIA responses."""

import re

from deepeval.metrics import BaseMetric, GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams


def extract_final_answer(response: str) -> str:
    """Take the last FINAL ANSWER line, falling back to the complete response."""
    matches = re.findall(r"FINAL ANSWER:\s*([^\r\n]*)", response, flags=re.IGNORECASE)
    answer = matches[-1] if matches else response
    return answer.replace("**", "").strip()


def score_answer(prediction: str, reference: str) -> bool:
    """Compare answers ignoring all whitespace and letter case."""
    return (
        "".join(prediction.split()).casefold() == "".join(reference.split()).casefold()
    )


class AnswerMatchMetric(BaseMetric):
    """Deterministic baseline; no judge model or additional API key required."""

    def __init__(self) -> None:
        self.threshold = 1.0
        self.async_mode = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        if test_case.expected_output is None:
            raise ValueError("Answer matching requires an expected output.")
        answer = extract_final_answer(test_case.actual_output)
        self.success = score_answer(answer, test_case.expected_output)
        self.score = float(self.success)
        self.reason = (
            "Final answer matches the reference ignoring case and whitespace."
            if self.success
            else "Final answer differs from the reference after normalization."
        )
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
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
