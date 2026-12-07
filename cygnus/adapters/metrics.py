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
    answer_fallback: str | None = None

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
            "answer_fallback": self.answer_fallback,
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
    """Append-only journal of one JSON object per example.

    ``append`` flushes each record, so a crash keeps every completed example.
    ``load`` skips a torn final line left by a crash during a write.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write(self, records: Sequence[ExampleEvaluation]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record.as_dict(), ensure_ascii=False) + "\n"
                )

    def reset(self) -> None:
        """Discard every stored record."""
        self.write(())

    def append(self, record: ExampleEvaluation) -> None:
        """Append one record and flush it before returning."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record.as_dict(), ensure_ascii=False) + "\n"
            )
            handle.flush()

    def load(self) -> list[ExampleEvaluation]:
        """Read every complete record, in file order."""
        if not self.path.exists():
            return []
        records: list[ExampleEvaluation] = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records.append(self._record(payload))
        return records

    def _record(self, payload: dict[str, object]) -> ExampleEvaluation:
        return ExampleEvaluation(
            model=str(payload["model"]),
            dataset=str(payload["dataset"]),
            example_id=str(payload["example_id"]),
            question=str(payload["question"]),
            response=str(payload["response"]),
            gold_answer=str(payload["gold_answer"]),
            outcome=int(payload["outcome"]),
            confidence=(
                None
                if payload["confidence"] is None
                else float(payload["confidence"])
            ),
            parse_status=ParseStatus(str(payload["parse_status"])),
            reask_response=(
                None
                if payload["reask_response"] is None
                else str(payload["reask_response"])
            ),
            answer_fallback=(
                None
                if payload.get("answer_fallback") is None
                else str(payload["answer_fallback"])
            ),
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
    generation wall times.

    The scoring and solve generations run concurrently on the same rollout
    replicas, so summed per-rollout durations must not be divided by a step
    wall time (that ratio can exceed 1). The report therefore reports the
    per-rollout generation share, per-rollout seconds, and the wall times as
    separate context columns. Under a saturated rollout server the model-time
    share is also the approximate wall-clock share of the generation window.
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
            "overall": self._overall(by_step),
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
        n = int(step_summary.get("n") or 0)
        scoring = float(step_summary.get("scoring_generate_sum_s") or 0.0)
        solve = float(step_summary.get("solve_generate_sum_s") or 0.0)
        return {
            "n": n,
            "scoring_generate_s": scoring,
            "solve_generate_s": solve,
            "scoring_generate_s_per_rollout": self._per_rollout(scoring, n),
            "solve_generate_s_per_rollout": self._per_rollout(solve, n),
            "scoring_share_of_generation": self._share(scoring, solve + scoring),
            "step_time_s": timing.get("timing_s/step"),
            "gen_time_s": timing.get("timing_s/gen"),
        }

    def _overall(
        self,
        by_step: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        scoring = sum(
            float(step.get("scoring_generate_sum_s") or 0.0)
            for step in by_step.values()
        )
        solve = sum(
            float(step.get("solve_generate_sum_s") or 0.0)
            for step in by_step.values()
        )
        n = sum(int(step.get("n") or 0) for step in by_step.values())
        return {
            "n": n,
            "scoring_generate_s": scoring,
            "solve_generate_s": solve,
            "scoring_generate_s_per_rollout": self._per_rollout(scoring, n),
            "solve_generate_s_per_rollout": self._per_rollout(solve, n),
            "scoring_share_of_generation": self._share(scoring, solve + scoring),
        }

    def _per_rollout(self, total: float, n: int) -> float | None:
        return total / n if n > 0 else None

    def _share(
        self, numerator: float, denominator: float | None
    ) -> float | None:
        if denominator is None or denominator <= 0.0:
            return None
        return numerator / denominator

