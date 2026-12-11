"""Question-cluster paired bootstrap using the existing calibration metrics."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal

from cygnus.reward.calibration import Calibrator


@dataclass(frozen=True)
class BootstrapConfig:
    """Reproducible resampling settings; percentiles use nearest rank."""

    seed: int = 0
    resample_count: int = 1000
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if self.resample_count <= 0:
            raise ValueError("resample_count must be positive")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be strictly between 0 and 1")


@dataclass(frozen=True)
class HealthBootstrapRollout:
    """Minimal inner rollout needed for paired calibration resampling."""

    question_hash: str
    rollout_index: int
    outcome: int
    confidence: float | None

    def identity(self) -> tuple[str, int]:
        return self.question_hash, self.rollout_index


@dataclass(frozen=True)
class BootstrapMetric:
    """Observed difference and an equal-tailed nearest-rank interval."""

    observed: float | None
    lower: float | None
    upper: float | None
    defined_count: int
    undefined_count: int

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ClusterPairedBootstrapReport:
    """All observable sampling, pairing, and metric evidence."""

    confidence_view: str
    cluster_key: str
    pair_key: str
    seed: int
    resample_count: int
    confidence_level: float
    percentile_method: str
    effective_cluster_count: int
    paired_cluster_count: int
    before_rollout_count: int
    after_rollout_count: int
    effective_rollout_count: int
    missing_before_count: int
    missing_after_count: int
    effective_calibration_rollout_counts: dict[str, int]
    metrics: dict[str, BootstrapMetric]
    status: str = "complete"

    def as_row(self) -> dict[str, object]:
        return {
            **{
                field: value
                for field, value in asdict(self).items()
                if field != "metrics"
            },
            "metrics": {name: metric.as_row() for name, metric in self.metrics.items()},
        }


class PercentileInterval:
    """Deterministic nearest-rank percentiles over defined resamples only."""

    def report(
        self,
        values: Sequence[float],
        undefined_count: int,
        confidence_level: float,
        observed: float | None = None,
    ) -> BootstrapMetric:
        if not values:
            return BootstrapMetric(None, None, None, 0, undefined_count)
        ordered = sorted(values)
        tail = (Decimal(1) - Decimal(str(confidence_level))) / Decimal(2)
        lower = self._at_decimal(ordered, tail)
        upper = self._at_decimal(ordered, Decimal(1) - tail)
        return BootstrapMetric(
            observed=observed,
            lower=lower,
            upper=upper,
            defined_count=len(values),
            undefined_count=undefined_count,
        )

    def _at_decimal(self, ordered: Sequence[float], probability: Decimal) -> float:
        """Evaluate ceil(p*n) exactly for the user-facing decimal level."""
        if probability <= 0:
            rank = 0
        else:
            numerator, denominator = probability.as_integer_ratio()
            rank = (numerator * len(ordered) + denominator - 1) // denominator - 1
        return ordered[min(len(ordered) - 1, max(0, rank))]

    def _at_fraction(
        self, ordered: Sequence[float], numerator: int, denominator: int
    ) -> float:
        rank = (numerator * len(ordered) + denominator - 1) // denominator - 1
        return ordered[min(len(ordered) - 1, max(0, rank))]


class QuestionClusterPairedBootstrap:
    """Resample complete question clusters and pair rollouts within them."""

    def __init__(
        self,
        calibrator: Calibrator | None = None,
        intervals: PercentileInterval | None = None,
    ) -> None:
        self.calibrator = calibrator or Calibrator()
        self.intervals = intervals or PercentileInterval()

    def compare(
        self,
        before: Sequence[HealthBootstrapRollout],
        after: Sequence[HealthBootstrapRollout],
        config: BootstrapConfig | None = None,
    ) -> ClusterPairedBootstrapReport:
        """Return ``after - before`` differences from saved observations.

        Only identities present at both checkpoints enter metrics. Missing
        identities are counted separately and never converted to incorrect.
        """
        config = config or BootstrapConfig()
        before_by_key = self._identities(before)
        after_by_key = self._identities(after)
        pairs = {
            key: (before_by_key[key], after_by_key[key])
            for key in before_by_key.keys() & after_by_key.keys()
        }
        if not pairs:
            raise ValueError("insufficient paired evidence: no complete rollouts")
        questions = tuple(sorted({key[0] for key in pairs}))
        clusters = {
            question: tuple(
                pair for key, pair in sorted(pairs.items()) if key[0] == question
            )
            for question in questions
        }
        rng = random.Random(config.seed)
        samples: dict[str, list[float]] = {
            "accuracy": [],
            "auroc": [],
            "brier": [],
            "ece": [],
        }
        undefined = {name: 0 for name in samples}
        observed = self._differences(
            [pair for question in questions for pair in clusters[question]]
        )
        for _ in range(config.resample_count):
            selected = [rng.choice(questions) for _ in questions]
            resampled = [pair for question in selected for pair in clusters[question]]
            differences = self._differences(resampled)
            for name, value in differences.items():
                if value is None:
                    undefined[name] += 1
                else:
                    samples[name].append(value)
        metrics = {}
        for name, values in samples.items():
            interval = self.intervals.report(
                values, undefined[name], config.confidence_level
            )
            metrics[name] = BootstrapMetric(
                observed=observed[name],
                lower=interval.lower,
                upper=interval.upper,
                defined_count=interval.defined_count,
                undefined_count=interval.undefined_count,
            )
        return ClusterPairedBootstrapReport(
            confidence_view="group_imputed",
            cluster_key="question_hash",
            pair_key="(question_hash, rollout_index)",
            seed=config.seed,
            resample_count=config.resample_count,
            confidence_level=config.confidence_level,
            percentile_method="nearest_rank_equal_tailed",
            effective_cluster_count=len(questions),
            paired_cluster_count=len(questions),
            before_rollout_count=len(before),
            after_rollout_count=len(after),
            effective_rollout_count=len(pairs),
            missing_before_count=len(after_by_key.keys() - before_by_key.keys()),
            missing_after_count=len(before_by_key.keys() - after_by_key.keys()),
            effective_calibration_rollout_counts={
                side: sum(pair[index].confidence is not None for pair in pairs.values())
                for side, index in (("before", 0), ("after", 1))
            },
            metrics=metrics,
        )

    def _differences(self, pairs) -> dict[str, float | None]:
        before = [pair[0] for pair in pairs]
        after = [pair[1] for pair in pairs]
        result = {
            "accuracy": self._mean([r.outcome for r in after])
            - self._mean([r.outcome for r in before])
            if pairs
            else None
        }
        for name, method in (
            ("auroc", self.calibrator.auroc),
            ("brier", self.calibrator.brier_score),
            ("ece", self.calibrator.expected_calibration_error),
        ):
            values = []
            for rollouts in (before, after):
                usable = [r for r in rollouts if r.confidence is not None]
                values.append(
                    method(
                        [r.confidence for r in usable],
                        [r.outcome for r in usable],
                    )
                )
            result[name] = (
                values[1] - values[0]
                if all(value is not None for value in values)
                else None
            )
        return result

    def _mean(self, values: Sequence[int]) -> float | None:
        return sum(values) / len(values) if values else None

    def _identities(self, records):
        identities = {}
        for record in records:
            if record.identity() in identities:
                raise ValueError(
                    f"duplicate checkpoint rollout identity: {record.identity()}"
                )
            identities[record.identity()] = record
        return identities
