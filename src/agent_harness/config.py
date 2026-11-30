"""Settings and environment-variable handling."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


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
        return cls(
            model=model,
            provider=os.environ.get("MODEL_PROVIDER", "auto").strip() or "auto",
            token=os.environ.get("HF_TOKEN") or None,
        )


@dataclass(frozen=True)
class DevEvalConfig:
    name: str
    instructions: str
    query: str = ""
    expected_answer: str = ""
    max_iterations: int = 3
    max_tokens: int = 128
    model: str | None = None
    task_id: str | None = None
    tools: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "DevEvalConfig":
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid evaluation YAML: {error}") from error
        if not isinstance(data, dict):
            raise ValueError("Evaluation config must be a YAML mapping.")
        if any(not isinstance(key, str) for key in data):
            raise ValueError("Evaluation setting names must be text.")
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"Unknown evaluation settings: {', '.join(sorted(unknown))}"
            )
        for key in ("name", "instructions"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"Evaluation setting '{key}' must be nonempty text.")
        if "task_id" in data:
            if not isinstance(data["task_id"], str) or not data["task_id"].strip():
                raise ValueError("Evaluation setting 'task_id' must be nonempty text.")
            if "query" in data or "expected_answer" in data:
                raise ValueError("Use either a GAIA task_id or query/expected_answer.")
        else:
            for key in ("query", "expected_answer"):
                if not isinstance(data.get(key), str) or not data[key].strip():
                    raise ValueError(
                        f"Evaluation setting '{key}' must be nonempty text."
                    )
        if "model" in data and (
            not isinstance(data["model"], str) or not data["model"].strip()
        ):
            raise ValueError("Evaluation setting 'model' must be nonempty text.")
        for key in ("max_iterations", "max_tokens"):
            value = data.get(key, cls.__dataclass_fields__[key].default)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"Evaluation setting '{key}' must be a positive integer."
                )
        tools = data.get("tools", [])
        if not isinstance(tools, list) or any(
            name not in ("math", "web_search") for name in tools
        ):
            raise ValueError(
                "Evaluation tools must be a list of math/web_search names."
            )
        if len(tools) != len(set(tools)):
            raise ValueError("Evaluation tools cannot contain duplicate names.")
        return cls(**data)
