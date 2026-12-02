"""Model settings for evaluations and environment-variable handling."""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSettings:
    model: str
    provider: str = "auto"
    token: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, default_model: str | None = None) -> "ModelSettings":
        model = os.environ.get("MODEL_NAME", "").strip() or default_model
        if not model:
            raise ValueError("Set MODEL_NAME to a hosted Hugging Face chat model ID.")
        provider: str = os.environ.get("MODEL_PROVIDER", "auto").strip() or "auto"
        return cls(
            model=model,
            provider=provider,
            token=os.environ.get(
                "OPENAI_API_KEY" if provider == "openai" else "HF_TOKEN"
            )
            or None,
        )
