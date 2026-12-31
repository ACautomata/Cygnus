"""Audit records and summary rows for one evaluation run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.datasets import DatasetSpec
from cygnus.adapters.judge import JudgeStatus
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
    judge_status: JudgeStatus
    candidate_answer: str | None
    answer_fallback: str | None = None
    finish_reason: str | None = None
    truncated: bool | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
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
            "judge_status": self.judge_status.value,
            "candidate_answer": self.candidate_answer,
            "answer_fallback": self.answer_fallback,
        }
        if self.finish_reason is not None:
            payload["finish_reason"] = self.finish_reason
        if self.truncated is not None:
            payload["truncated"] = self.truncated
        return payload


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
    judge_parse_failures: int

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
            "judge_parse_failures": self.judge_parse_failures,
        }


@dataclass(frozen=True)
class MetricAverage:
    """Mean of one metric across a paper partition (ID or OOD)."""

    datasets: int
    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None

    @classmethod
    def from_rows(cls, rows: Sequence[EvaluationRow]) -> MetricAverage:
        return cls(
            datasets=len(rows),
            accuracy=cls.mean(row.accuracy for row in rows),
            auroc=cls.mean(row.auroc for row in rows),
            brier_score=cls.mean(row.brier_score for row in rows),
            ece=cls.mean(row.ece for row in rows),
        )

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.metric_mean",
            property="Arithmetic mean of present partition values.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "present partition values"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_metric_average_filters_missing_brier_scores",
            ),
        ),
    )
    def mean(values: Iterable[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        return sum(present) / len(present) if present else None

    def as_dict(self) -> dict[str, object]:
        return {
            "datasets": self.datasets,
            "accuracy": self.accuracy,
            "auroc": self.auroc,
            "brier_score": self.brier_score,
            "ece": self.ece,
        }


@dataclass(frozen=True)
class ModelSummary:
    """One model's ID and OOD averages over the evaluated datasets."""

    model: str
    id_average: MetricAverage | None
    ood_average: MetricAverage | None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "id_average": (
                self.id_average.as_dict() if self.id_average is not None else None
            ),
            "ood_average": (
                self.ood_average.as_dict() if self.ood_average is not None else None
            ),
        }


@dataclass(frozen=True)
class PaperSummary:
    """Per-model ID and OOD averages over the evaluated datasets."""

    models: tuple[ModelSummary, ...]

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[EvaluationRow],
        datasets: Sequence[DatasetSpec],
    ) -> PaperSummary:
        domains = {spec.name: spec.domain for spec in datasets}
        model_names: list[str] = []
        for row in rows:
            if row.model not in model_names:
                model_names.append(row.model)
        summaries = []
        for model_name in model_names:
            model_rows = [row for row in rows if row.model == model_name]
            id_rows = [row for row in model_rows if domains.get(row.dataset) == "id"]
            ood_rows = [row for row in model_rows if domains.get(row.dataset) == "ood"]
            summaries.append(
                ModelSummary(
                    model=model_name,
                    id_average=(MetricAverage.from_rows(id_rows) if id_rows else None),
                    ood_average=(
                        MetricAverage.from_rows(ood_rows) if ood_rows else None
                    ),
                )
            )
        return cls(models=tuple(summaries))

    def as_dict(self) -> dict[str, object]:
        return {"models": [summary.as_dict() for summary in self.models]}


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
                handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")

    def reset(self) -> None:
        """Discard every stored record."""
        self.write(())

    def append(self, record: ExampleEvaluation) -> None:
        """Append one record and flush it before returning."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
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
                None if payload["confidence"] is None else float(payload["confidence"])
            ),
            parse_status=ParseStatus(str(payload["parse_status"])),
            reask_response=(
                None
                if payload["reask_response"] is None
                else str(payload["reask_response"])
            ),
            judge_status=JudgeStatus(str(payload["judge_status"])),
            candidate_answer=(
                None
                if payload.get("candidate_answer") is None
                else str(payload["candidate_answer"])
            ),
            answer_fallback=(
                None
                if payload.get("answer_fallback") is None
                else str(payload["answer_fallback"])
            ),
            finish_reason=(
                None
                if payload.get("finish_reason") is None
                else str(payload["finish_reason"])
            ),
            truncated=(
                None if payload.get("truncated") is None else bool(payload["truncated"])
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
        summary: PaperSummary | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "metadata": metadata,
            "results": [row.as_dict() for row in rows],
        }
        if summary is not None:
            payload["summary"] = summary.as_dict()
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
            float(step.get("solve_generate_sum_s") or 0.0) for step in by_step.values()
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

    def _share(self, numerator: float, denominator: float | None) -> float | None:
        if denominator is None or denominator <= 0.0:
            return None
        return numerator / denominator
