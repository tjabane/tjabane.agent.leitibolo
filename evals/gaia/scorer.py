"""Answer grading for GAIA predictions."""

import re
import string


def normalize_answer(value: str) -> str:
    """Apply conservative text normalization before exact comparison."""
    value = value.strip().casefold()
    value = value.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", value)


def score_answer(prediction: str, reference: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)
