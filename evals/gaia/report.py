"""Summarize simple GAIA evaluation results."""

from collections.abc import Iterable

from .schemas import EvalResult


def summarize(results: Iterable[EvalResult]) -> dict[str, int | float]:
    rows = list(results)
    count = len(rows)
    return {
        "attempted": count,
        "correct": sum(row.correct for row in rows),
        "accuracy": sum(row.correct for row in rows) / count if count else 0.0,
        "duration_seconds": round(sum(row.duration_seconds for row in rows), 6),
    }
