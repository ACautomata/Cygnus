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


class ScoringCostReport:
    """Join per-step scoring time from reward diagnostics with step timing.

    ``reward_summary.json`` supplies the per-step scoring and solve generation
    seconds gathered in the AgentLoop. ``metrics.jsonl`` supplies the step and
    generation wall times. The report answers two questions per step:
    how much of the generation time was scoring, and how much of the whole
    training step was scoring.
    """

    def compute(
        self,
        reward_summary: dict[str, object],
        metrics: Sequence[dict[str, object]],
    ) -> dict[str, object]:
        by_step = reward_summary.get("by_step") or {}
        metrics_by_step = self._metrics_by_step(metrics)
        rows: dict[str, dict[str, object]] = {}
        for key, step_summary in by_step.items():
            step = int(key)
            timing = metrics_by_step.get(step, {})
            rows[key] = self._row(step_summary, timing)
        return {
            "steps": len(rows),
            "by_step": rows,
            "overall": self._overall(by_step, rows),
        }

    def _metrics_by_step(
        self, metrics: Sequence[dict[str, object]]
    ) -> dict[int, dict[str, float]]:
        by_step: dict[int, dict[str, float]] = {}
        for entry in metrics:
            step = entry.get("step")
            data = entry.get("data") or {}
            if step is None or not isinstance(data, dict):
                continue
            by_step[int(step)] = {
                key: float(value)
                for key, value in data.items()
                if key in {"timing_s/step", "timing_s/gen"}
                and isinstance(value, (int, float))
            }
        return by_step

    def _row(
        self,
        step_summary: dict[str, object],
        timing: dict[str, float],
    ) -> dict[str, object]:
        scoring = float(step_summary.get("scoring_generate_sum_s") or 0.0)
        solve = float(step_summary.get("solve_generate_sum_s") or 0.0)
        step_time = timing.get("timing_s/step")
        gen_time = timing.get("timing_s/gen")
        return {
            "n": int(step_summary.get("n") or 0),
            "scoring_generate_s": scoring,
            "solve_generate_s": solve,
            "scoring_share_of_generation": self._share(scoring, solve + scoring),
            "step_time_s": step_time,
            "gen_time_s": gen_time,
            "scoring_share_of_step": self._share(scoring, step_time),
            "scoring_share_of_gen_window": self._share(scoring, gen_time),
        }

    def _overall(
        self,
        by_step: dict[str, dict[str, object]],
        rows: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        scoring = sum(
            float(step.get("scoring_generate_sum_s") or 0.0)
            for step in by_step.values()
        )
        solve = sum(
            float(step.get("solve_generate_sum_s") or 0.0)
            for step in by_step.values()
        )
        step_time = sum(
            row["step_time_s"]
            for row in rows.values()
            if row["step_time_s"] is not None
        )
        gen_time = sum(
            row["gen_time_s"]
            for row in rows.values()
            if row["gen_time_s"] is not None
        )
        return {
            "scoring_generate_s": scoring,
            "solve_generate_s": solve,
            "scoring_share_of_generation": self._share(scoring, solve + scoring),
            "step_time_s": step_time if step_time else None,
            "gen_time_s": gen_time if gen_time else None,
            "scoring_share_of_step": (
                self._share(scoring, step_time) if step_time else None
            ),
            "scoring_share_of_gen_window": (
                self._share(scoring, gen_time) if gen_time else None
            ),
        }

    def _share(
        self, numerator: float, denominator: float | None
    ) -> float | None:
        if denominator is None or denominator <= 0.0:
            return None
        return numerator / denominator

