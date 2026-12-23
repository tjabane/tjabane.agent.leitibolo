"""Read GAIA dataset rows as tasks."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import try_to_load_from_cache

from .behaviour import BASE, read_csv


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
        """Map GAIA column names to Python field names."""
        return cls(
            task_id=row["task_id"],
            question=row["Question"],
            level=int(row["Level"]),
            final_answer=row.get("Final answer"),
            file_name=row.get("file_name") or "",
            file_path=row.get("file_path") or "",
            annotator_metadata=row.get("Annotator Metadata"),
        )


def load_tasks(
    level: int = 1,
    split: str = "validation",
    top_n: int | None = None,
    *,
    include_attachments: bool = True,
) -> list[GaiaTask]:
    """Load one difficulty level from GAIA's 2023 dataset.

    Requires Hugging Face dataset access. Downloads are cached by datasets.
    Set top_n to return at most the first N tasks in dataset order; None loads all.
    Set include_attachments=False to exclude file tasks before applying top_n.
    """
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError("GAIA level must be 1, 2, or 3.")
    if split not in ("validation", "test"):
        raise ValueError("GAIA split must be 'validation' or 'test'.")
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n must be a nonnegative integer or None.")
    if top_n == 0:
        return []

    rows = load_dataset("gaia-benchmark/GAIA", f"2023_level{level}", split=split)
    eligible = (
        row
        for row in rows
        if include_attachments or not (row.get("file_name") or row.get("file_path"))
    )
    return [GaiaTask.from_row(row) for row in islice(eligible, top_n)]


def load_non_visual_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select tagged Level 1 validation tasks in dataset order.

    Args:
        top_n: Maximum number of eligible tasks, or None for the full cohort.

    Returns:
        Non-visual tasks with local attachment paths when available.

    Raises:
        ValueError: The limit is invalid or the dataset and tags disagree.
    """
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n must be a nonnegative integer or None.")
    tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
    tasks: list[GaiaTask] = load_tasks()
    if len(tasks) != len(tags) or {t.task_id for t in tasks} != tags.keys():
        raise ValueError(
            "GAIA Level 1 validation IDs do not match the capability tags."
        )
    selected: list[GaiaTask] = []
    task: GaiaTask
    tag: dict[str, str]
    cached: object
    for task in tasks:
        if len(selected) == top_n:
            break
        tag = tags[task.task_id]
        if {"image", "video", "audio"}.intersection(tag["inputs"].split()):
            continue
        if {"visual", "speech"}.intersection(tag["skills"].split()):
            continue
        if task.file_path and not Path(task.file_path).is_file():
            cached = try_to_load_from_cache(
                "gaia-benchmark/GAIA", task.file_path, repo_type="dataset"
            )
            if isinstance(cached, str):
                task = replace(task, file_path=cached)
        selected.append(task)
    return selected
