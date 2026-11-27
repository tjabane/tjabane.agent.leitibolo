"""Small types used by the GAIA evaluation runner."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalResult:
    task_id: str
    prediction: str
    reference_answer: str
    correct: bool
    duration_seconds: float
