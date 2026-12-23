"""Model settings for evaluations and environment-variable handling."""

import os
from dataclasses import dataclass, field

from agent_harness.llm import ReasoningEffort


@dataclass(frozen=True)
class ModelSettings:
    model: str
    provider: str = "auto"
    token: str | None = field(default=None, repr=False)
    reasoning_effort: ReasoningEffort | None = None

    @classmethod
    def from_env(
        cls,
        default_model: str | None = None,
        *,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> "ModelSettings":
        """Load model settings with an optional CLI override.

        Args:
            default_model: Model to use when MODEL_NAME is empty.
            reasoning_effort: Explicit effort overriding MODEL_REASONING_EFFORT.

        Returns:
            Settings for the answering model.

        Raises:
            ValueError: The model is missing or the configured effort is invalid.
        """
        model: str | None = os.environ.get("MODEL_NAME", "").strip() or default_model
        if not model:
            raise ValueError("Set MODEL_NAME to a hosted Hugging Face chat model ID.")
        provider: str = os.environ.get("MODEL_PROVIDER", "auto").strip() or "auto"
        raw: str = os.environ.get("MODEL_REASONING_EFFORT", "").strip().lower()
        if reasoning_effort is None and raw:
            try:
                reasoning_effort = ReasoningEffort(raw)
            except ValueError as error:
                raise ValueError(
                    "MODEL_REASONING_EFFORT must be one of "
                    f"{', '.join(ReasoningEffort)}."
                ) from error
        return cls(
            model=model,
            provider=provider,
            reasoning_effort=reasoning_effort,
            token=os.environ.get(
                "OPENAI_API_KEY" if provider == "openai" else "HF_TOKEN"
            )
            or None,
        )
