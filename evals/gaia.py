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


def load_non_visual_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select tagged Level 1 validation tasks (44 tasks: non-visual + Q10/Q28).

    Includes the two visual spreadsheet tasks (Q10 and Q28) solvable via code,
    while excluding image, video, audio, speech, and web-visual tasks.

    Args:
        top_n: Maximum number of eligible tasks, or None for the full cohort.

    Returns:
        Eligible Level 1 tasks with local attachment paths when available.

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
    for task in tasks:
        if len(selected) == top_n:
            break
        tag = tags[task.task_id]
        inputs: set[str] = set(tag["inputs"].split())
        skills: set[str] = set(tag["skills"].split())
        if {"image", "video", "audio"}.intersection(inputs):
            continue
        if "speech" in skills:
            continue
        if "visual" in skills and "xlsx" not in inputs:
            continue
        selected.append(_resolve_attachment_path(task))
    return selected


def load_spreadsheet_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select the tagged Level 1 visual spreadsheet tasks (Q10 and Q28).

    Args:
        top_n: Maximum number of eligible tasks, or None for all matching tasks.

    Returns:
        Visual spreadsheet tasks in dataset order with local attachment paths
        resolved when available.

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
    for task in tasks:
        if len(selected) == top_n:
            break
        tag = tags[task.task_id]
        if "xlsx" not in tag["inputs"].split():
            continue
        if "visual" not in tag["skills"].split():
            continue
        selected.append(_resolve_attachment_path(task))
    return selected


def load_web_visual_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select the tagged Level 1 web-visual layout tasks (Q14 and Q44).

    Args:
        top_n: Maximum number of eligible tasks, or None for all matching tasks.

    Returns:
        Web-only visual tasks in dataset order.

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
    for task in tasks:
        if len(selected) == top_n:
            break
        tag = tags[task.task_id]
        inputs: set[str] = set(tag["inputs"].split())
        skills: set[str] = set(tag["skills"].split())
        if inputs != {"web"} or "visual" not in skills:
            continue
        selected.append(_resolve_attachment_path(task))
    return selected


def load_image_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select the tagged Level 1 static image tasks (Q17 and Q22).

    Args:
        top_n: Maximum number of eligible tasks, or None for all matching tasks.

    Returns:
        Image attachment tasks in dataset order with local paths resolved when
        available.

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
    for task in tasks:
        if len(selected) == top_n:
            break
        tag = tags[task.task_id]
        if "image" not in tag["inputs"].split():
            continue
        selected.append(_resolve_attachment_path(task))
    return selected


_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".wma", ".opus"}
)


def load_audio_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select the GAIA validation audio tasks (Level 1 Q31/Q45 and Level 2 Q27).

    Args:
        top_n: Maximum number of eligible tasks, or None for all matching tasks.

    Returns:
        Audio attachment tasks in level and dataset order with local attachment
        paths resolved when available.

    Raises:
        ValueError: The limit is invalid or Level 1 dataset and tags disagree.
    """
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n must be a nonnegative integer or None.")
    if top_n == 0:
        return []
    tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
    level_1_tasks: list[GaiaTask] = load_tasks(level=1)
    if (
        len(level_1_tasks) != len(tags)
        or {t.task_id for t in level_1_tasks} != tags.keys()
    ):
        raise ValueError(
            "GAIA Level 1 validation IDs do not match the capability tags."
        )
    selected: list[GaiaTask] = []
    task: GaiaTask
    for task in level_1_tasks:
        if len(selected) == top_n:
            return selected
        tag: dict[str, str] = tags[task.task_id]
        if "audio" not in tag["inputs"].split():
            continue
        selected.append(_resolve_attachment_path(task))

    level_2_tasks: list[GaiaTask] = load_tasks(level=2)
    for task in level_2_tasks:
        if len(selected) == top_n:
            return selected
        suffix: str = Path(task.file_name or task.file_path).suffix.lower()
        if suffix not in _AUDIO_EXTENSIONS:
            continue
        selected.append(_resolve_attachment_path(task))
    return selected


def load_video_tasks(top_n: int | None = None) -> list[GaiaTask]:
    """Select the tagged Level 1 video validation tasks (Q5, Q27, and Q34).

    Args:
        top_n: Maximum number of eligible tasks, or None for all matching tasks.

    Returns:
        Level 1 video tasks in dataset order with local attachment paths
        resolved when available.

    Raises:
        ValueError: The limit is invalid or the dataset and tags disagree.
    """
    if top_n is not None and (type(top_n) is not int or top_n < 0):
        raise ValueError("top_n must be a nonnegative integer or None.")
    if top_n == 0:
        return []
    tags: dict[str, dict[str, str]] = read_csv(BASE / "level_1.csv")
    tasks: list[GaiaTask] = load_tasks(level=1)
    if len(tasks) != len(tags) or {t.task_id for t in tasks} != tags.keys():
        raise ValueError(
            "GAIA Level 1 validation IDs do not match the capability tags."
        )
    selected: list[GaiaTask] = []
    task: GaiaTask
    for task in tasks:
        if len(selected) == top_n:
            break
        tag: dict[str, str] = tags[task.task_id]
        if "video" not in tag["inputs"].split():
            continue
        selected.append(_resolve_attachment_path(task))
    return selected
