"""Aggregate usage reported by Chat Completions providers."""

from collections.abc import Mapping
from dataclasses import dataclass


def _field(data: object, name: str) -> object:
    """Read an SDK attribute or a nested JSON field.

    Args:
        data: SDK object or mapping.
        name: Requested field.

    Returns:
        Field value or None when absent.
    """
    return data.get(name) if isinstance(data, Mapping) else getattr(data, name, None)


def completion_usage(usage: object) -> dict[str, int]:
    """Extract reported counts without retaining provider response content.

    Args:
        usage: Provider usage object, or None when omitted.

    Returns:
        Available token counts for one response.
    """
    counts: dict[str, int] = {}
    key: str
    value: object
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = _field(usage, key)
        if type(value) is int:
            counts[key] = value
    value = _field(_field(usage, "completion_tokens_details"), "reasoning_tokens")
    if type(value) is int:
        counts["reasoning_tokens"] = value
    return counts


@dataclass
class TokenUsage:
    """Count returned completions across workers on the same event loop."""

    responses: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    reasoning_tokens: int | None = 0

    def record(self, usage: dict[str, int]) -> None:
        """Accumulate complete metrics, leaving incomplete totals unknown.

        Args:
            usage: Counts for one returned completion.
        """
        self.responses += 1
        self.input_tokens = (
            self.input_tokens + usage["prompt_tokens"]
            if self.input_tokens is not None and "prompt_tokens" in usage
            else None
        )
        self.output_tokens = (
            self.output_tokens + usage["completion_tokens"]
            if self.output_tokens is not None and "completion_tokens" in usage
            else None
        )
        self.reasoning_tokens = (
            self.reasoning_tokens + usage["reasoning_tokens"]
            if self.reasoning_tokens is not None and "reasoning_tokens" in usage
            else None
        )

    def summary(self) -> dict[str, int | None]:
        """Summarize usage without treating missing measurements as zero.

        Returns:
            Response count and token totals for returned completions.
        """
        return {
            "responses": self.responses,
            "input_tokens": self.input_tokens if self.responses else None,
            "output_tokens": self.output_tokens if self.responses else None,
            "reasoning_tokens": self.reasoning_tokens if self.responses else None,
        }
