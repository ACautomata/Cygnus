"""Audit records and summary rows for one evaluation run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from cygnus.reward.model import ParseStatus


@dataclass(frozen=True)
class ExampleEvaluation:
    """One model answer plus the confidence and correctness read from it."""

    model: str
    dataset: str
    example_id: str
    question: str
    response: str
    gold_answer: str
    outcome: int
    confidence: float | None
    parse_status: ParseStatus
    reask_response: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "example_id": self.example_id,
            "question": self.question,
            "response": self.response,
            "gold_answer": self.gold_answer,
            "outcome": self.outcome,
            "confidence": self.confidence,
            "parse_status": self.parse_status.value,
            "reask_response": self.reask_response,
        }


@dataclass(frozen=True)
class EvaluationRow:
    """The paper's result table row for one model and one dataset."""

    model: str
    dataset: str
    n: int
    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None
    mean_confidence: float | None
    parse_failures: int
    reask_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "n": self.n,
            "accuracy": self.accuracy,
            "auroc": self.auroc,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "mean_confidence": self.mean_confidence,
            "parse_failures": self.parse_failures,
            "reask_count": self.reask_count,
        }


class JsonlEvaluationLog:
    """Writes one JSON object per example for audit and later re-aggregation."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write(self, records: Sequence[ExampleEvaluation]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record.as_dict(), ensure_ascii=False) + "\n"
                )


class JsonResultWriter:
    """Writes the run metadata and the model x dataset summary rows."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write(
        self,
        rows: Sequence[EvaluationRow],
        metadata: dict[str, object],
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metadata": metadata,
            "results": [row.as_dict() for row in rows],
        }
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
