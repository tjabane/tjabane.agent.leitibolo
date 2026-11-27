"""Load one public GAIA validation task."""

from datasets import load_dataset


def load_task(task_id: str) -> dict[str, str]:
    """Fetch a task by ID from GAIA's public Level 1 validation split."""
    dataset = load_dataset("gaia-benchmark/GAIA", "2023_level1", split="validation")
    for row in dataset:
        if row["task_id"] == task_id:
            return row
    raise ValueError(f"Task {task_id!r} was not found in 2023_level1 validation")
