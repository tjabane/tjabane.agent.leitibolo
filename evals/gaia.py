"""Read GAIA dataset rows as tasks."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import try_to_load_from_cache


@dataclass(frozen=True)
class GaiaTask:
    """One dataset row, including evaluator-only answers and annotations.

    Only the question and attachments should be supplied to the agent.
    Test-split reference answers may be empty or unavailable.
    """

    task_id: str
    question: str
    level: int
    final_answer: str | None
    file_name: str
    file_path: str
    annotator_metadata: dict[str, str] | None

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "GaiaTask":
        """Map GAIA column names to Python field names.

        Args:
            row: Mapping containing GAIA dataset columns.

        Returns:
            Parsed ``GaiaTask`` instance.
        """
        return cls(
            task_id=row["task_id"],
            question=row["Question"],
            level=int(row["Level"]),
            final_answer=row.get("Final answer"),
            file_name=row.get("file_name") or "",
            file_path=row.get("file_path") or "",
            annotator_metadata=row.get("Annotator Metadata"),
        )


def _resolve_attachment_path(task: GaiaTask) -> GaiaTask:
    """Resolve a dataset-relative attachment path from the local HF cache.

    Args:
        task: GAIA task whose ``file_path`` may point to a dataset repo path.

    Returns:
        Task with ``file_path`` replaced by the local cached file path when
        available, or the original task unchanged.
    """
    if task.file_path and not Path(task.file_path).is_file():
        cached: object = try_to_load_from_cache(
            "gaia-benchmark/GAIA", task.file_path, repo_type="dataset"
        )
        if isinstance(cached, str):
            return replace(task, file_path=cached)
    return task


def load_tasks(
    level: int = 1,
    split: str = "validation",
    top_n: int | None = None,
    *,
    include_attachments: bool = True,
) -> list[GaiaTask]:
    """Load one difficulty level from GAIA's 2023 dataset.

    Requires Hugging Face dataset access. Downloads are cached by ``datasets``.
    Local attachment paths are resolved from the Hugging Face cache when present.

    Args:
        level: GAIA difficulty level (1, 2, or 3).
        split: Dataset split (``"validation"`` or ``"test"``).
        top_n: Maximum number of tasks to return in dataset order, or ``None``
            for all tasks.
        include_attachments: Whether to include tasks that reference local files.

    Returns:
        Selected ``GaiaTask`` instances in dataset order.

    Raises:
        ValueError: If ``level``, ``split``, or ``top_n`` is invalid.
    """
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError("GAIA level must be 1, 2, or 3.")
    if split not in ("validation", "test"):
        raise ValueError("GAIA split must be 'validation' or 'test'.")
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n must be a nonnegative integer or None.")
    if top_n == 0:
        return []

    rows: Any = load_dataset(
        "gaia-benchmark/GAIA", f"2023_level{level}", split=split
    )
    eligible = (
        row
        for row in rows
        if include_attachments or not (row.get("file_name") or row.get("file_path"))
    )
    return [
        _resolve_attachment_path(GaiaTask.from_row(row))
        for row in islice(eligible, top_n)
    ]
