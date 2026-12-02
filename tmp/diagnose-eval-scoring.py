"""Audit saved GAIA answers against a pinned official scorer without model calls."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from contextlib import redirect_stdout
from http.client import HTTPResponse
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.request import urlopen

ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AUDIT_DIR: Path = ROOT / ".runs/score-audit"
REPORT_PATH: Path = ROOT / (
    ".runs/evals/20261201T164037742034Z-76862e6c484749bcafa1a0a65ff0cc6a/results.json"
)
OFFICIAL_REVISION: str = "9f133d71362e77b3539f1514f31b9c101a545fec"
OFFICIAL_URL: str = (
    "https://huggingface.co/spaces/gaia-benchmark/leaderboard/resolve/"
    f"{OFFICIAL_REVISION}/scorer.py"
)
OFFICIAL_SHA256: str = (
    "0d44c07f3046eec521697c22e3eaca8719cc81e422a8eaf32695c5f22bdac6e2"
)


def load_official_scorer() -> ModuleType:
    """Load the inspected scorer, downloading its pinned source if absent.

    Returns:
        The pinned scorer module, whose provenance is saved beside it.

    Raises:
        RuntimeError: If the scorer cannot be loaded or its checksum differs.
        OSError: If the pinned source cannot be downloaded or read.
    """
    source_path: Path = AUDIT_DIR / "official_scorer.py"
    if not source_path.exists():
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        response: HTTPResponse
        with urlopen(OFFICIAL_URL, timeout=30) as response:
            source_path.write_bytes(response.read())
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        raise RuntimeError(
            "Official scorer checksum does not match the inspected source."
        )
    spec: Any = importlib.util.spec_from_file_location(
        "official_gaia_scorer", source_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Download the pinned official scorer before running the audit."
        )
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(prediction: str, reference: str, official: ModuleType) -> dict[str, Any]:
    """Compare one answer under the local and official normalization policies.

    Args:
        prediction: Extracted model answer.
        reference: Dataset reference answer.
        official: Pinned official scorer module.

    Returns:
        Both scores and the inputs used to compute them.
    """
    from evals.metrics import score_answer

    with redirect_stdout(io.StringIO()):
        official_score: bool = bool(official.question_scorer(prediction, reference))
    return {
        "prediction": prediction,
        "reference": reference,
        "current_match": score_answer(prediction, reference),
        "official_match": official_score,
    }


def main() -> None:
    """Write an offline scorer comparison with separate runtime-error diagnostics."""
    from evals.metrics import extract_final_answer

    official: ModuleType = load_official_scorer()
    report: dict[str, Any] = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    traces: list[dict[str, Any]] = json.loads(
        REPORT_PATH.with_name("traces.json").read_text(encoding="utf-8")
    )["traces"]
    rows: list[dict[str, Any]] = []
    index: int
    row: dict[str, Any]
    for index, row in enumerate(report["results"]):
        result: dict[str, Any] = {
            "task_id": row["task"]["task_id"],
            "runtime_error": row["error"],
            "recorded_correct": row["correct"],
        }
        reference: str = row["task"]["final_answer"]
        if row["error"] is None and row["answer"] is not None:
            result.update(compare(row["answer"], reference, official))
        else:
            candidates: list[str] = [
                event["message"]["content"]
                for event in traces[index]["events"] or []
                if event["message"]["type"] == "model_message"
            ]
            if candidates:
                result["unreturned_candidate_diagnostic"] = compare(
                    extract_final_answer(candidates[-1]), reference, official
                )
        rows.append(result)

    cases: list[tuple[str, str, str]] = [
        ("numeric decimal", "17.0", "17"),
        ("numeric exponent", "1.7e1", "17"),
        ("numeric currency/grouping", "$1,000", "1000"),
        ("numeric percent", "50%", "50"),
        ("invalid internal numeric space", "1 7", "17"),
        ("single text punctuation", "human-oriented", "human oriented"),
        ("numeric list", "1.0,2.00", "1,2"),
        ("list delimiter", "Paris;Berlin", "Paris,Berlin"),
        ("meaningful list punctuation", "a-b,c", "ab,c"),
        ("wrong unit", "17000", "17"),
        ("wrong answer scope", "INT. THE CASTLE - DAY", "THE CASTLE"),
    ]
    probes: list[dict[str, Any]] = []
    label: str
    prediction: str
    expected: str
    for label, prediction, expected in cases:
        probes.append({"case": label, **compare(prediction, expected, official)})
    extraction: list[dict[str, str]] = []
    raw: str
    for raw in (
        "FINAL ANSWER:\nExplanation follows, not an answer field.",
        "FINAL ANSWER: ```17```",
        "FINAL ANSWER: 17\nNote: use the label FINAL ANSWER: in future replies.",
    ):
        extraction.append({"raw": raw, "extracted": extract_final_answer(raw)})
    output: dict[str, Any] = {
        "official_source": {
            "revision": OFFICIAL_REVISION,
            "url": OFFICIAL_URL,
            "sha256": OFFICIAL_SHA256,
        },
        "saved_report": str(REPORT_PATH.relative_to(ROOT)),
        "stored_summary": report["summary"],
        "tasks": rows,
        "official_rescore_of_returned_answers": {
            "correct": sum(row.get("official_match") is True for row in rows),
            "wrong": sum(row.get("official_match") is False for row in rows),
            "runtime_errors": sum(row["runtime_error"] is not None for row in rows),
            "total": len(rows),
        },
        "normalization_probes": probes,
        "extraction_probes": extraction,
    }
    destination: Path = AUDIT_DIR / "diagnosis.json"
    destination.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
