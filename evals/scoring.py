"""Versioned answer extraction and GAIA-compatible deterministic scoring.

The comparison policy follows the official GAIA leaderboard scorer at revision
9f133d71362e77b3539f1514f31b9c101a545fec. Empty and non-finite answers are rejected
instead of reproducing its invalid-number-to-infinity sentinel behavior.
"""

import math
import re
import string

GAIA_SCORER_REVISION: str = "9f133d71362e77b3539f1514f31b9c101a545fec"
SCORER_VERSION: str = "gaia-compatible-v1"
EXTRACTION_VERSION: str = "final-answer-line-v2"
_MARKER: re.Pattern[str] = re.compile(
    r"^(?P<opening>\*\*|__)?FINAL[ \t]+ANSWER"
    r"(?P<before>\*\*|__)?[ \t]*:(?P<after>\*\*|__)?[ \t]*(?P<value>.*)$",
    re.IGNORECASE,
)


def scoring_metadata() -> dict[str, str]:
    """Return fresh provenance for the active grading policy.

    Returns:
        Scorer version, upstream revision, and independent parser version.
    """
    return {
        "scorer": SCORER_VERSION,
        "gaia_scorer_revision": GAIA_SCORER_REVISION,
        "answer_extraction": EXTRACTION_VERSION,
    }


def _unwrap_inline(value: str) -> str:
    """Remove balanced presentation wrappers without deleting internal punctuation.

    Args:
        value: Answer text or a complete marker line.

    Returns:
        Trimmed text without balanced Markdown emphasis or code wrappers.
    """
    value = value.strip()
    changed: bool = True
    wrapper: str
    while changed:
        changed = False
        for wrapper in ("```", "`", "**", "__"):
            if (
                len(value) >= 2 * len(wrapper)
                and value.startswith(wrapper)
                and value.endswith(wrapper)
            ):
                value = value[len(wrapper) : -len(wrapper)].strip()
                changed = True
                break
    return value


def extract_final_answer(response: str) -> str:
    """Extract the last standalone answer marker, or use the plain response.

    Markers must start a line, outside quoted/code examples. An empty marker
    stays empty instead of consuming the next line. A complete response wrapped
    in a single text code fence is accepted, as are balanced inline wrappers.

    Args:
        response: Complete model response without evaluator-only reference data.

    Returns:
        The extracted answer, including an empty string for an empty declaration.
    """
    content: str = response.strip()
    lines: list[str] = content.splitlines()
    if (
        len(lines) >= 3
        and lines[0].lower() in ("```", "```text", "```plaintext")
        and lines[-1] == "```"
        and not any(line.strip().startswith("```") for line in lines[1:-1])
    ):
        content = "\n".join(lines[1:-1]).strip()
        lines = content.splitlines()
    answer: str | None = None
    fence: str | None = None
    line: str
    for line in lines:
        stripped: str = line.strip()
        if stripped.startswith(("```", "~~~")):
            token: str = stripped[:3]
            # Inline fenced values are not multiline example blocks.
            if len(stripped) > 3 and stripped.endswith(token):
                continue
            if fence is None:
                fence = token
            elif fence == token:
                fence = None
            continue
        if fence is not None:
            continue
        match: re.Match[str] | None = _MARKER.fullmatch(stripped)
        if match is not None:
            value: str = match.group("value")
            opening: str | None = match.group("opening")
            if match.group("after") and (opening is None or match.group("before")):
                value = match.group("after") + value
            if (
                opening
                and not match.group("before")
                and not match.group("after")
                and value.endswith(opening)
            ):
                value = value[: -len(opening)]
            answer = _unwrap_inline(value)
    return answer if answer is not None else _unwrap_inline(content)


def _number(value: str, *, prediction: bool = False) -> float | None:
    """Parse a number with GAIA's limited prediction-side symbol normalization.

    Args:
        value: Number text to parse.
        prediction: Whether to remove dollar/percent signs and grouping commas.

    Returns:
        The parsed float, or None when parsing fails.
    """
    if prediction:
        value = value.translate(str.maketrans("", "", "$%,"))
    try:
        return float(value)
    except ValueError:
        return None


def _text(value: str, *, remove_punctuation: bool) -> str:
    """Normalize GAIA text without changing the numeric policy.

    Args:
        value: Text to compare.
        remove_punctuation: Whether ASCII punctuation is insignificant.

    Returns:
        Lowercase text without whitespace and, optionally, ASCII punctuation.
    """
    normalized: str = "".join(value.split()).lower()
    return (
        normalized.translate(str.maketrans("", "", string.punctuation))
        if remove_punctuation
        else normalized
    )


def score_answer(prediction: str, reference: str) -> bool:
    """Compare numbers, ordered lists, or ordinary text using the reference type.

    No unit conversions, substring matching, or numeric tolerance are applied.

    Args:
        prediction: Extracted answer supplied by the model.
        reference: Dataset reference, never supplied to the runtime agent.

    Returns:
        Whether the answer matches under the versioned GAIA-compatible policy.
    """
    if not prediction.strip() or not reference.strip():
        return False
    reference_number: float | None = _number(reference)
    if reference_number is not None:
        predicted_number: float | None = _number(prediction, prediction=True)
        return (
            predicted_number is not None
            and math.isfinite(reference_number)
            and math.isfinite(predicted_number)
            and predicted_number == reference_number
        )
    if "," in reference or ";" in reference:
        expected: list[str] = re.split(r"[,;]", reference)
        actual: list[str] = re.split(r"[,;]", prediction)
        if len(actual) != len(expected):
            return False
        predicted_item: str
        reference_item: str
        for predicted_item, reference_item in zip(actual, expected, strict=True):
            if _number(reference_item) is not None:
                if not score_answer(predicted_item, reference_item):
                    return False
            elif _text(predicted_item, remove_punctuation=False) != _text(
                reference_item, remove_punctuation=False
            ):
                return False
        return True
    return _text(prediction, remove_punctuation=True) == _text(
        reference, remove_punctuation=True
    )
