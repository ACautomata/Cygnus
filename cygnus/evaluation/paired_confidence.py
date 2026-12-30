"""Inner report rules for paired dual-path confidence evaluation.

One saved solve segment feeds two confidence request paths. This module turns
the per-path observations into:

- per-path, per-dataset calibration rows (total ``n``, valid calibration
  ``n``, accuracy, AUROC, Brier score, ECE, mean confidence, parse failures,
  and truncated confidence responses);
- per-path ID/OOD partition averages that never merge the two paths;
- per-example paired differences keyed by stable sample identity, with
  missing paths kept as missing instead of dropped or fabricated;
- question-cluster paired bootstrap intervals over the paired metrics, with
  an explicit ``insufficient_evidence`` status when the requested statistic
  cannot be defined.

The module is inner: it depends only on the reward calibration kernel and the
health bootstrap kernel, never on adapters or training frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.health.bootstrap import (
    BootstrapConfig,
    BootstrapMetric,
    HealthBootstrapRollout,
    QuestionClusterPairedBootstrap,
)
from cygnus.reward.calibration import Calibrator
from cygnus.reward.confidence_paths import ConfidenceRequestPath


class PairedEvidenceStatus(str, Enum):
    """Whether the paired bootstrap could define the requested statistics."""

    COMPLETE = "complete"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class SolveIdentity:
    """Stable identity of one saved solve segment and its shared outcome."""

    model: str
    dataset: str
    domain: str
    example_id: str
    question_hash: str
    outcome: int

    @property
    def key(self) -> tuple[str, str, str]:
        return self.model, self.dataset, self.example_id


@dataclass(frozen=True)
class PathObservation:
    """One confidence generation for one saved solve segment and path."""

    identity: SolveIdentity
    path: ConfidenceRequestPath
    confidence: float | None
    parse_failed: bool
    truncated: bool


@dataclass(frozen=True)
class PathCalibrationRow:
    """Calibration and protocol counts for one path on one dataset."""

    model: str
    dataset: str
    domain: str
    request_path: ConfidenceRequestPath
    n: int
    valid_calibration_n: int
    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None
    mean_confidence: float | None
    parse_failures: int
    truncated_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "dataset": self.dataset,
            "domain": self.domain,
            "request_path": self.request_path.value,
            "n": self.n,
            "valid_calibration_n": self.valid_calibration_n,
            "accuracy": self.accuracy,
            "auroc": self.auroc,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "mean_confidence": self.mean_confidence,
            "parse_failures": self.parse_failures,
            "truncated_count": self.truncated_count,
        }


@dataclass(frozen=True)
class PathPartitionAverage:
    """Average of one path's dataset rows over one ID or OOD partition."""

    model: str
    request_path: ConfidenceRequestPath
    domain: str
    datasets: int
    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None
    mean_confidence: float | None

    @classmethod
    def from_rows(
        cls, rows: Sequence[PathCalibrationRow]
    ) -> "PathPartitionAverage":
        first = rows[0]
        return cls(
            model=first.model,
            request_path=first.request_path,
            domain=first.domain,
            datasets=len(rows),
            accuracy=cls.mean(row.accuracy for row in rows),
            auroc=cls.mean(row.auroc for row in rows),
            brier_score=cls.mean(row.brier_score for row in rows),
            ece=cls.mean(row.ece for row in rows),
            mean_confidence=cls.mean(row.mean_confidence for row in rows),
        )

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.partition_mean",
            property="Arithmetic mean of present partition values.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "present partition values"},
            tests=(
                "tests/evaluation/test_paired_confidence.py::TestPairedConfidence::test_partition_averages_keep_id_and_ood_and_never_merge_paths",
            ),
        ),
    )
    def mean(values: Iterable[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        return sum(present) / len(present) if present else None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "request_path": self.request_path.value,
            "domain": self.domain,
            "datasets": self.datasets,
            "accuracy": self.accuracy,
            "auroc": self.auroc,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "mean_confidence": self.mean_confidence,
        }


@dataclass(frozen=True)
class PairedExampleDifference:
    """One solve segment's two confidence records and their paired deltas."""

    identity: SolveIdentity
    training_prompt: PathObservation | None
    user_followup: PathObservation | None

    @property
    def complete(self) -> bool:
        return (
            self.training_prompt is not None
            and self.user_followup is not None
        )

    @property
    def missing_paths(self) -> tuple[ConfidenceRequestPath, ...]:
        missing: list[ConfidenceRequestPath] = []
        if self.training_prompt is None:
            missing.append(ConfidenceRequestPath.TRAINING_PROMPT)
        if self.user_followup is None:
            missing.append(ConfidenceRequestPath.USER_FOLLOWUP)
        return tuple(missing)

    @property
    def training_prompt_brier(self) -> float | None:
        return self._brier(self.training_prompt)

    @property
    def user_followup_brier(self) -> float | None:
        return self._brier(self.user_followup)

    @property
    def delta_confidence(self) -> float | None:
        if self.training_prompt is None or self.user_followup is None:
            return None
        before = self.training_prompt.confidence
        after = self.user_followup.confidence
        if before is None or after is None:
            return None
        return after - before

    @property
    def delta_brier(self) -> float | None:
        before = self.training_prompt_brier
        after = self.user_followup_brier
        if before is None or after is None:
            return None
        return after - before

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.identity.model,
            "dataset": self.identity.dataset,
            "domain": self.identity.domain,
            "example_id": self.identity.example_id,
            "question_hash": self.identity.question_hash,
            "outcome": self.identity.outcome,
            "complete": self.complete,
            "missing_paths": [path.value for path in self.missing_paths],
            "training_prompt": self._path_dict(self.training_prompt),
            "user_followup": self._path_dict(self.user_followup),
            "delta_confidence": self.delta_confidence,
            "delta_brier": self.delta_brier,
        }

    @check(
        Lean(project="cygnus", module="Frontier.Audit.InformationState", theorem="Frontier.audit_cond_brier_risk_decomp"),
        relation=Relation(
            id="confidence.paired_loss",
            property="One squared-error summand before averaging.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], paired observation present"),),
            mapping={"C": "identity.outcome", "q": "observation.confidence"},
            tests=(
                "tests/evaluation/test_paired_confidence.py::TestPairedConfidence::test_paired_differences_use_stable_identity_and_keep_missing_pairs",
            ),
        ),
    )
    def _brier(self, observation: PathObservation | None) -> float | None:
        if observation is None or observation.confidence is None:
            return None
        return (observation.confidence - self.identity.outcome) ** 2

    @staticmethod
    def _path_dict(
        observation: PathObservation | None,
    ) -> dict[str, object]:
        if observation is None:
            return {"present": False}
        return {
            "present": True,
            "confidence": observation.confidence,
            "parse_failed": observation.parse_failed,
            "truncated": observation.truncated,
        }


@dataclass(frozen=True)
class PairedBootstrapReport:
    """Question-cluster paired bootstrap over one model's paired paths."""

    model: str
    status: PairedEvidenceStatus
    reason: str | None
    seed: int
    resample_count: int
    confidence_level: float
    cluster_key: str
    pair_key: str
    effective_cluster_count: int
    paired_cluster_count: int
    effective_rollout_count: int
    missing_training_prompt_count: int
    missing_user_followup_count: int
    effective_calibration_rollout_counts: Mapping[str, int]
    metrics: Mapping[str, BootstrapMetric]
    undefined_metrics: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "status": self.status.value,
            "reason": self.reason,
            "seed": self.seed,
            "resample_count": self.resample_count,
            "confidence_level": self.confidence_level,
            "cluster_key": self.cluster_key,
            "pair_key": self.pair_key,
            "effective_cluster_count": self.effective_cluster_count,
            "paired_cluster_count": self.paired_cluster_count,
            "effective_rollout_count": self.effective_rollout_count,
            "missing_training_prompt_count": self.missing_training_prompt_count,
            "missing_user_followup_count": self.missing_user_followup_count,
            "effective_calibration_rollout_counts": dict(
                self.effective_calibration_rollout_counts
            ),
            "metrics": {
                name: metric.as_row()
                for name, metric in self.metrics.items()
            },
            "undefined_metrics": list(self.undefined_metrics),
        }


@dataclass(frozen=True)
class PairedConfidenceReport:
    """The complete inner paired-confidence report."""

    path_rows: tuple[PathCalibrationRow, ...]
    partition_averages: tuple[PathPartitionAverage, ...]
    paired_examples: tuple[PairedExampleDifference, ...]
    pairing: Mapping[str, int]
    bootstraps: tuple[PairedBootstrapReport, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "path_rows": [row.as_dict() for row in self.path_rows],
            "partition_averages": [
                average.as_dict() for average in self.partition_averages
            ],
            "paired_examples": [
                example.as_dict() for example in self.paired_examples
            ],
            "pairing": dict(self.pairing),
            "bootstraps": [
                bootstrap.as_dict() for bootstrap in self.bootstraps
            ],
        }


class PairedConfidenceReporter:
    """Builds the paired-confidence report from saved solves and observations."""

    REQUEST_PATHS = (
        ConfidenceRequestPath.TRAINING_PROMPT,
        ConfidenceRequestPath.USER_FOLLOWUP,
    )
    METRIC_NAMES = ("accuracy", "auroc", "brier", "ece")
    CALIBRATION_METRIC_NAMES = ("auroc", "brier", "ece")
    CONFIDENCE_VIEW = "strict_parse"

    def __init__(
        self,
        calibrator: Calibrator | None = None,
        bootstrap: QuestionClusterPairedBootstrap | None = None,
    ) -> None:
        self.calibrator = calibrator or Calibrator()
        self.bootstrap = bootstrap or QuestionClusterPairedBootstrap(
            self.calibrator
        )

    def report(
        self,
        solves: Sequence[SolveIdentity],
        observations: Sequence[PathObservation],
        bootstrap_config: BootstrapConfig | None = None,
    ) -> PairedConfidenceReport:
        config = bootstrap_config or BootstrapConfig()
        solves_by_key = self._solves_by_key(solves)
        observations_by_key = self._observations_by_key(
            observations, solves_by_key
        )
        paired = self._paired_examples(solves_by_key, observations_by_key)
        rows = self._path_rows(observations)
        return PairedConfidenceReport(
            path_rows=tuple(rows),
            partition_averages=tuple(self._partition_averages(rows)),
            paired_examples=tuple(paired),
            pairing=self._pairing(paired),
            bootstraps=tuple(
                self._bootstrap_for_model(
                    model, solves, observations, config
                )
                for model in sorted({solve.model for solve in solves})
            ),
        )

    def _solves_by_key(
        self, solves: Sequence[SolveIdentity]
    ) -> dict[tuple[str, str, str], SolveIdentity]:
        by_key: dict[tuple[str, str, str], SolveIdentity] = {}
        for solve in solves:
            if solve.key in by_key:
                raise ValueError(
                    f"duplicate solve identity: {solve.key!r}"
                )
            by_key[solve.key] = solve
        return by_key

    def _observations_by_key(
        self,
        observations: Sequence[PathObservation],
        solves_by_key: Mapping[tuple[str, str, str], SolveIdentity],
    ) -> dict[tuple[tuple[str, str, str], ConfidenceRequestPath], PathObservation]:
        by_key: dict[
            tuple[tuple[str, str, str], ConfidenceRequestPath], PathObservation
        ] = {}
        for observation in observations:
            solve = solves_by_key.get(observation.identity.key)
            if solve is None:
                raise ValueError(
                    "observation has no saved solve segment for "
                    f"{observation.identity.key!r}"
                )
            if observation.identity != solve:
                raise ValueError(
                    "observation identity does not match the saved solve "
                    f"segment for {observation.identity.key!r}"
                )
            key = (observation.identity.key, observation.path)
            if key in by_key:
                raise ValueError(
                    "duplicate observation for "
                    f"{observation.identity.key!r} ({observation.path.value})"
                )
            by_key[key] = observation
        return by_key

    def _paired_examples(
        self,
        solves_by_key: Mapping[tuple[str, str, str], SolveIdentity],
        observations_by_key: Mapping[
            tuple[tuple[str, str, str], ConfidenceRequestPath], PathObservation
        ],
    ) -> list[PairedExampleDifference]:
        paired: list[PairedExampleDifference] = []
        for key in sorted(solves_by_key):
            solve = solves_by_key[key]
            paired.append(
                PairedExampleDifference(
                    identity=solve,
                    training_prompt=observations_by_key.get(
                        (key, ConfidenceRequestPath.TRAINING_PROMPT)
                    ),
                    user_followup=observations_by_key.get(
                        (key, ConfidenceRequestPath.USER_FOLLOWUP)
                    ),
                )
            )
        return paired

    def _path_rows(
        self, observations: Sequence[PathObservation]
    ) -> list[PathCalibrationRow]:
        grouped: dict[
            tuple[str, str, str, ConfidenceRequestPath],
            list[PathObservation],
        ] = {}
        for observation in observations:
            key = (
                observation.identity.model,
                observation.identity.dataset,
                observation.identity.domain,
                observation.path,
            )
            grouped.setdefault(key, []).append(observation)
        rows = [
            self._row(model, dataset, domain, path, group)
            for (model, dataset, domain, path), group in grouped.items()
        ]
        rows.sort(
            key=lambda row: (
                row.model,
                self.REQUEST_PATHS.index(row.request_path),
                row.dataset,
            )
        )
        return rows

    def _row(
        self,
        model: str,
        dataset: str,
        domain: str,
        path: ConfidenceRequestPath,
        observations: Sequence[PathObservation],
    ) -> PathCalibrationRow:
        confidences = [observation.confidence for observation in observations]
        outcomes = [
            observation.identity.outcome for observation in observations
        ]
        calibration = self.calibrator.report(confidences, outcomes)
        present = [
            confidence
            for confidence in confidences
            if confidence is not None
        ]
        return PathCalibrationRow(
            model=model,
            dataset=dataset,
            domain=domain,
            request_path=path,
            n=len(observations),
            valid_calibration_n=calibration.n,
            accuracy=self._mean(outcomes),
            auroc=calibration.auroc,
            brier_score=calibration.brier_score,
            ece=calibration.ece,
            mean_confidence=self._mean(present),
            parse_failures=sum(
                1
                for observation in observations
                if observation.parse_failed and not observation.truncated
            ),
            truncated_count=sum(
                1 for observation in observations if observation.truncated
            ),
        )

    def _partition_averages(
        self, rows: Sequence[PathCalibrationRow]
    ) -> list[PathPartitionAverage]:
        grouped: dict[
            tuple[str, ConfidenceRequestPath, str],
            list[PathCalibrationRow],
        ] = {}
        for row in rows:
            key = (row.model, row.request_path, row.domain)
            grouped.setdefault(key, []).append(row)
        averages = [
            PathPartitionAverage.from_rows(group)
            for group in grouped.values()
        ]
        averages.sort(
            key=lambda average: (
                average.model,
                self.REQUEST_PATHS.index(average.request_path),
                average.domain,
            )
        )
        return averages

    def _pairing(
        self, paired: Sequence[PairedExampleDifference]
    ) -> dict[str, int]:
        return {
            "total_solves": len(paired),
            "complete_pairs": sum(1 for pair in paired if pair.complete),
            "missing_training_prompt": sum(
                1 for pair in paired if pair.training_prompt is None
            ),
            "missing_user_followup": sum(
                1 for pair in paired if pair.user_followup is None
            ),
            "missing_both": sum(
                1
                for pair in paired
                if pair.training_prompt is None
                and pair.user_followup is None
            ),
        }

    def _bootstrap_for_model(
        self,
        model: str,
        solves: Sequence[SolveIdentity],
        observations: Sequence[PathObservation],
        config: BootstrapConfig,
    ) -> PairedBootstrapReport:
        model_solves = [solve for solve in solves if solve.model == model]
        model_observations = [
            observation
            for observation in observations
            if observation.identity.model == model
        ]
        rollout_indices = self._rollout_indices(model_solves)
        before = self._rollouts(
            model_observations,
            ConfidenceRequestPath.TRAINING_PROMPT,
            rollout_indices,
        )
        after = self._rollouts(
            model_observations,
            ConfidenceRequestPath.USER_FOLLOWUP,
            rollout_indices,
        )
        before_ids = {rollout.identity() for rollout in before}
        after_ids = {rollout.identity() for rollout in after}
        complete_ids = before_ids & after_ids
        if not complete_ids:
            return self._insufficient_report(
                model,
                config,
                before,
                after,
                before_ids,
                after_ids,
                reason="no_complete_pairs",
            )
        cluster_report = self.bootstrap.compare(
            before,
            after,
            config,
            confidence_view=self.CONFIDENCE_VIEW,
        )
        undefined = tuple(
            name
            for name in self.CALIBRATION_METRIC_NAMES
            if cluster_report.metrics[name].defined_count == 0
        )
        calibration_defined = any(
            cluster_report.metrics[name].defined_count > 0
            for name in self.CALIBRATION_METRIC_NAMES
        )
        status = (
            PairedEvidenceStatus.COMPLETE
            if calibration_defined
            else PairedEvidenceStatus.INSUFFICIENT_EVIDENCE
        )
        reason = None if calibration_defined else "no_defined_calibration_resamples"
        return PairedBootstrapReport(
            model=model,
            status=status,
            reason=reason,
            seed=config.seed,
            resample_count=config.resample_count,
            confidence_level=config.confidence_level,
            cluster_key=cluster_report.cluster_key,
            pair_key=cluster_report.pair_key,
            effective_cluster_count=cluster_report.effective_cluster_count,
            paired_cluster_count=cluster_report.paired_cluster_count,
            effective_rollout_count=cluster_report.effective_rollout_count,
            missing_training_prompt_count=cluster_report.missing_before_count,
            missing_user_followup_count=cluster_report.missing_after_count,
            effective_calibration_rollout_counts={
                "training_prompt": cluster_report.effective_calibration_rollout_counts[
                    "before"
                ],
                "user_followup": cluster_report.effective_calibration_rollout_counts[
                    "after"
                ],
            },
            metrics=cluster_report.metrics,
            undefined_metrics=undefined,
        )

    def _insufficient_report(
        self,
        model: str,
        config: BootstrapConfig,
        before: Sequence[HealthBootstrapRollout],
        after: Sequence[HealthBootstrapRollout],
        before_ids: set[tuple[str, int]],
        after_ids: set[tuple[str, int]],
        reason: str,
    ) -> PairedBootstrapReport:
        return PairedBootstrapReport(
            model=model,
            status=PairedEvidenceStatus.INSUFFICIENT_EVIDENCE,
            reason=reason,
            seed=config.seed,
            resample_count=config.resample_count,
            confidence_level=config.confidence_level,
            cluster_key="question_hash",
            pair_key="(question_hash, rollout_index)",
            effective_cluster_count=0,
            paired_cluster_count=0,
            effective_rollout_count=0,
            missing_training_prompt_count=len(after_ids - before_ids),
            missing_user_followup_count=len(before_ids - after_ids),
            effective_calibration_rollout_counts={
                "training_prompt": sum(
                    1 for rollout in before if rollout.confidence is not None
                ),
                "user_followup": sum(
                    1 for rollout in after if rollout.confidence is not None
                ),
            },
            metrics={
                name: BootstrapMetric(None, None, None, 0, 0)
                for name in self.METRIC_NAMES
            },
            undefined_metrics=self.METRIC_NAMES,
        )

    def _rollout_indices(
        self, solves: Sequence[SolveIdentity]
    ) -> dict[tuple[str, str, str], int]:
        by_question: dict[str, list[SolveIdentity]] = {}
        for solve in solves:
            by_question.setdefault(solve.question_hash, []).append(solve)
        indices: dict[tuple[str, str, str], int] = {}
        for question_solves in by_question.values():
            ordered = sorted(
                question_solves,
                key=lambda solve: (solve.dataset, solve.example_id),
            )
            for index, solve in enumerate(ordered):
                indices[solve.key] = index
        return indices

    def _rollouts(
        self,
        observations: Sequence[PathObservation],
        path: ConfidenceRequestPath,
        rollout_indices: Mapping[tuple[str, str, str], int],
    ) -> list[HealthBootstrapRollout]:
        return [
            HealthBootstrapRollout(
                question_hash=observation.identity.question_hash,
                rollout_index=rollout_indices[observation.identity.key],
                outcome=observation.identity.outcome,
                confidence=observation.confidence,
            )
            for observation in observations
            if observation.path is path
        ]

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.paired_mean",
            property="Arithmetic mean of path values.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "path values"},
            tests=(
                "tests/evaluation/test_paired_confidence.py::TestPairedConfidence::test_each_path_reports_calibration_counts_and_failure_totals",
            ),
        ),
    )
    def _mean(values: Iterable[float | int]) -> float | None:
        present = list(values)
        return sum(present) / len(present) if present else None
