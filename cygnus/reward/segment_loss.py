"""Segment token-mean policy loss and the joint solve/scoring update inputs.

``rubric-rlcr-st`` updates one shared actor with two independent segment
losses. Each segment is a token-mean over its own effective tokens:

    L_solve   = sum_{solve tokens}   surrogate / N_solve
    L_scoring = sum_{scoring tokens} surrogate / N_scoring
    L         = L_solve + lambda * L_scoring

Each token keeps its own behavior-policy old logprob, importance ratio, and
standard PPO clip. There is no value network and no separate critique weight.
Invalid or truncated scoring rows carry a zero loss mask, so they contribute
zero effective tokens and zero loss while remaining in the segment telemetry.

Everything here is framework-free pure Python; tensor assembly and the actor
update stay in the outer verl adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.model import ParseStatus
from cygnus.reward.scoring_arm import (
    ScoringTrainingConfig,
    SegmentType,
)
from cygnus.reward.segment_training import SegmentTrainingRow

_RATIO_DELTA_LIMIT = 700.0


@dataclass(frozen=True)
class PpoClipConfig:
    """The standard PPO ratio clip of one shared actor update."""

    clip_ratio: float = 0.2
    clip_ratio_low: float | None = None
    clip_ratio_high: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "clip_ratio", float(self.clip_ratio))
        if not math.isfinite(self.clip_ratio) or self.clip_ratio <= 0.0:
            raise ValueError(
                f"clip_ratio must be a positive finite number, got "
                f"{self.clip_ratio!r}"
            )
        low = (
            self.clip_ratio
            if self.clip_ratio_low is None
            else float(self.clip_ratio_low)
        )
        high = (
            self.clip_ratio
            if self.clip_ratio_high is None
            else float(self.clip_ratio_high)
        )
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("clip_ratio_low and clip_ratio_high must be finite")
        if low < 0.0 or high < 0.0:
            raise ValueError("clip_ratio_low and clip_ratio_high must be >= 0")
        object.__setattr__(self, "clip_ratio_low", low)
        object.__setattr__(self, "clip_ratio_high", high)

    @property
    def lower_bound(self) -> float:
        return 1.0 - self.clip_ratio_low

    @property
    def upper_bound(self) -> float:
        return 1.0 + self.clip_ratio_high

    def clip(self, ratio: float) -> float:
        """Clip one importance ratio to the configured PPO interval."""
        return min(max(ratio, self.lower_bound), self.upper_bound)

    def is_clipped(self, ratio: float) -> bool:
        return ratio < self.lower_bound or ratio > self.upper_bound


@dataclass(frozen=True)
class SegmentPolicySample:
    """One training row's token-level inputs to the segment policy loss."""

    segment_type: SegmentType
    old_logprobs: tuple[float, ...]
    new_logprobs: tuple[float, ...]
    advantages: tuple[float, ...]
    loss_mask: tuple[int, ...]
    reward: float = 0.0
    advantage: float | None = None
    confidence: float | None = None
    accepted: bool = True
    parse_failed: bool = False
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.segment_type, SegmentType):
            object.__setattr__(
                self, "segment_type", SegmentType(self.segment_type)
            )
        old = tuple(float(value) for value in self.old_logprobs)
        new = tuple(float(value) for value in self.new_logprobs)
        advantages = tuple(float(value) for value in self.advantages)
        mask = tuple(int(flag) for flag in self.loss_mask)
        object.__setattr__(self, "old_logprobs", old)
        object.__setattr__(self, "new_logprobs", new)
        object.__setattr__(self, "advantages", advantages)
        object.__setattr__(self, "loss_mask", mask)
        length = len(mask)
        if len(old) != length or len(new) != length or len(advantages) != length:
            raise ValueError(
                "old_logprobs, new_logprobs, advantages, and loss_mask must "
                f"share one length, got {len(old)}, {len(new)}, "
                f"{len(advantages)}, {length}"
            )
        if any(flag not in (0, 1) for flag in mask):
            raise ValueError("loss_mask entries must be 0 or 1")
        for name, values in (
            ("old_logprobs", old),
            ("new_logprobs", new),
            ("advantages", advantages),
        ):
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name} must be finite")
        reward = float(self.reward)
        if not math.isfinite(reward):
            raise ValueError(f"segment reward must be finite, got {reward!r}")
        object.__setattr__(self, "reward", reward)
        if self.advantage is not None:
            advantage = float(self.advantage)
            if not math.isfinite(advantage):
                raise ValueError("advantage must be finite")
            object.__setattr__(self, "advantage", advantage)
        if self.confidence is not None:
            confidence = float(self.confidence)
            if not math.isfinite(confidence):
                raise ValueError("confidence must be finite")
            object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "accepted", bool(self.accepted))
        object.__setattr__(self, "parse_failed", bool(self.parse_failed))
        object.__setattr__(self, "truncated", bool(self.truncated))

    @property
    def effective_tokens(self) -> int:
        return sum(self.loss_mask)

    def ratios(self) -> tuple[float, ...]:
        """The per-token importance ratios of this row."""
        return tuple(
            math.exp(
                min(
                    max(new - old, -_RATIO_DELTA_LIMIT),
                    _RATIO_DELTA_LIMIT,
                )
            )
            for old, new in zip(self.old_logprobs, self.new_logprobs)
        )

    def token_surrogates(self, clip: PpoClipConfig) -> tuple[float, ...]:
        """The per-token PPO surrogate loss (negative of the clipped objective)."""
        return tuple(
            -min(ratio * advantage, clip.clip(ratio) * advantage)
            for ratio, advantage in zip(self.ratios(), self.advantages)
        )


@dataclass(frozen=True)
class RatioSummary:
    """Logprob and importance-ratio summary over a segment's effective tokens."""

    token_count: int
    mean_old_logprob: float | None
    mean_new_logprob: float | None
    mean_ratio: float | None
    min_ratio: float | None
    max_ratio: float | None
    clipped_fraction: float | None


@dataclass(frozen=True)
class SegmentLossResult:
    """One segment's token-mean policy loss and its ratio summary."""

    segment_type: SegmentType
    loss: float
    effective_tokens: int
    ratio_summary: RatioSummary


class SegmentTokenMeanPolicyLoss:
    """Token-mean PPO policy loss over one segment type's effective tokens."""

    def __init__(self, clip: PpoClipConfig | None = None) -> None:
        self.clip = clip or PpoClipConfig()

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_invalid_group_zero_loss",
        ),
        relation=Relation(
            id="training.segment_loss.compute.segment_invalid_group_zero_loss",
            property="The masked numerator and token count are zero. Python tests check the zero-loss fallback.",
            conditions=(Condition("domain", "Every loss mask is zero."),),
            mapping={
                "rows": "samples with PPO surrogate token values",
            },
            tests=(
                "tests/reward/test_segment_loss.py::TestSegmentLoss::test_empty_effective_tokens_give_zero_loss_without_nan",
                "tests/reward/test_segment_loss.py::TestSegmentLoss::test_segment_token_mean_divides_by_its_own_effective_tokens",
            ),
        ),
    )
    def compute(
        self,
        samples: Sequence[SegmentPolicySample],
        segment_type: SegmentType | None = None,
    ) -> SegmentLossResult:
        samples = tuple(samples)
        resolved = self._segment_type(samples, segment_type)
        total = 0.0
        effective = 0
        ratios: list[float] = []
        old_values: list[float] = []
        new_values: list[float] = []
        clipped = 0
        for sample in samples:
            surrogates = sample.token_surrogates(self.clip)
            sample_ratios = sample.ratios()
            for index, mask in enumerate(sample.loss_mask):
                if not mask:
                    continue
                total += surrogates[index]
                effective += 1
                ratio = sample_ratios[index]
                ratios.append(ratio)
                old_values.append(sample.old_logprobs[index])
                new_values.append(sample.new_logprobs[index])
                if self.clip.is_clipped(ratio):
                    clipped += 1
        loss = total / effective if effective else 0.0
        return SegmentLossResult(
            segment_type=resolved,
            loss=loss,
            effective_tokens=effective,
            ratio_summary=self._summary(
                effective, ratios, old_values, new_values, clipped
            ),
        )

    def _segment_type(
        self,
        samples: Sequence[SegmentPolicySample],
        segment_type: SegmentType | None,
    ) -> SegmentType:
        if not samples:
            if segment_type is None:
                raise ValueError(
                    "a segment loss needs at least one sample or an explicit "
                    "segment type"
                )
            return segment_type
        types = {sample.segment_type for sample in samples}
        if len(types) > 1:
            described = ", ".join(sorted(item.value for item in types))
            raise ValueError(
                f"one segment loss call mixes segment types ({described}): "
                "solve and scoring losses are computed separately"
            )
        found = next(iter(types))
        if segment_type is not None and found is not segment_type:
            raise ValueError(
                f"expected {segment_type.value} samples, got {found.value}"
            )
        return found

    def _summary(
        self,
        effective: int,
        ratios: Sequence[float],
        old_values: Sequence[float],
        new_values: Sequence[float],
        clipped: int,
    ) -> RatioSummary:
        if not effective:
            return RatioSummary(
                token_count=0,
                mean_old_logprob=None,
                mean_new_logprob=None,
                mean_ratio=None,
                min_ratio=None,
                max_ratio=None,
                clipped_fraction=None,
            )
        return RatioSummary(
            token_count=effective,
            mean_old_logprob=sum(old_values) / effective,
            mean_new_logprob=sum(new_values) / effective,
            mean_ratio=sum(ratios) / effective,
            min_ratio=min(ratios),
            max_ratio=max(ratios),
            clipped_fraction=clipped / effective,
        )


@dataclass(frozen=True)
class JointSegmentLoss:
    """The shared actor's joint loss ``L_solve + lambda * L_scoring``."""

    solve: SegmentLossResult
    scoring: SegmentLossResult
    scoring_weight: float
    solve_contribution: float
    scoring_contribution: float
    total: float


class JointSegmentLossCombiner:
    """Combine the two segment token-mean losses with the configured weight."""

    def __init__(self, config: ScoringTrainingConfig | None = None) -> None:
        self.config = config or ScoringTrainingConfig()

    @property
    def scoring_weight(self) -> float:
        """The scoring loss weight lambda recorded in the arm provenance."""
        return self.config.scoring_loss_weight

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_joint_main_arm",
        ),
        relation=Relation(
            id="training.segment_loss.combine.segment_joint_main_arm",
            property="Add the two independently normalized losses.",
            conditions=(Condition("domain", "Main arm with scoring_loss_weight = 1."),),
            mapping={
                "solve": "solve token mean",
                "scoring": "scoring token mean",
            },
            tests=(
                "tests/reward/test_segment_loss.py::TestSegmentLoss::test_joint_loss_is_solve_plus_lambda_scoring_from_config_provenance",
            ),
        ),
    )
    def combine(
        self, solve: SegmentLossResult, scoring: SegmentLossResult
    ) -> JointSegmentLoss:
        if solve.segment_type is not SegmentType.SOLVE:
            raise ValueError(
                "the solve loss must come from the solve segment, got "
                f"{solve.segment_type.value!r}"
            )
        if scoring.segment_type is not SegmentType.SCORING:
            raise ValueError(
                "the scoring loss must come from the scoring segment, got "
                f"{scoring.segment_type.value!r}"
            )
        weight = self.scoring_weight
        solve_contribution = solve.loss
        scoring_contribution = weight * scoring.loss
        return JointSegmentLoss(
            solve=solve,
            scoring=scoring,
            scoring_weight=weight,
            solve_contribution=solve_contribution,
            scoring_contribution=scoring_contribution,
            total=solve_contribution + scoring_contribution,
        )


class GradientEvidenceStatus(str, Enum):
    """Whether the training stack reported a real per-segment gradient norm."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class SegmentGradientEvidence:
    """Per-segment gradient norm, or an explicit evidence gap."""

    segment_type: SegmentType
    status: GradientEvidenceStatus
    gradient_norm: float | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.segment_type, SegmentType):
            object.__setattr__(
                self, "segment_type", SegmentType(self.segment_type)
            )
        if not isinstance(self.status, GradientEvidenceStatus):
            object.__setattr__(
                self, "status", GradientEvidenceStatus(self.status)
            )
        if self.status is GradientEvidenceStatus.AVAILABLE:
            if self.gradient_norm is None:
                raise ValueError(
                    "available gradient evidence requires a gradient_norm"
                )
            norm = float(self.gradient_norm)
            if not math.isfinite(norm) or norm < 0.0:
                raise ValueError(
                    "gradient_norm must be a non-negative finite number, got "
                    f"{norm!r}"
                )
            object.__setattr__(self, "gradient_norm", norm)
            if self.reason is not None:
                raise ValueError(
                    "available gradient evidence must not carry a gap reason"
                )
        else:
            if self.gradient_norm is not None:
                raise ValueError(
                    "unavailable gradient evidence must not carry a "
                    "gradient_norm"
                )
            if not self.reason:
                raise ValueError(
                    "unavailable gradient evidence requires a reason"
                )

    @classmethod
    def unavailable(
        cls, segment_type: SegmentType, reason: str
    ) -> SegmentGradientEvidence:
        return cls(
            segment_type=segment_type,
            status=GradientEvidenceStatus.UNAVAILABLE,
            reason=reason,
        )


@dataclass(frozen=True)
class SegmentUpdateTelemetry:
    """Per-segment update telemetry for one shared actor update."""

    segment_type: SegmentType
    rows: int
    effective_tokens: int
    reward_mean: float | None
    advantage_mean: float | None
    nonzero_advantage_proportion: float | None
    unique_confidences: int
    accepted: int
    parse_failures: int
    truncated: int
    loss: float
    ratio_summary: RatioSummary
    gradient_evidence: SegmentGradientEvidence


class SegmentUpdateTelemetryBuilder:
    """Build per-segment telemetry from the loss samples and evidence."""

    UNAVAILABLE_REASON = (
        "the training stack did not report per-segment gradient norms; this "
        "is an evidence gap, not a gradient measurement"
    )

    def build(
        self,
        samples: Sequence[SegmentPolicySample],
        loss: SegmentLossResult,
        gradient_evidence: SegmentGradientEvidence | None = None,
    ) -> SegmentUpdateTelemetry:
        samples = tuple(samples)
        evidence = gradient_evidence or SegmentGradientEvidence.unavailable(
            loss.segment_type, self.UNAVAILABLE_REASON
        )
        if evidence.segment_type is not loss.segment_type:
            raise ValueError(
                "gradient evidence segment type does not match the segment: "
                f"{evidence.segment_type.value!r} != "
                f"{loss.segment_type.value!r}"
            )
        rewards = [sample.reward for sample in samples]
        advantages = [
            sample.advantage
            for sample in samples
            if sample.advantage is not None
        ]
        confidences = {
            sample.confidence
            for sample in samples
            if sample.accepted and sample.confidence is not None
        }
        return SegmentUpdateTelemetry(
            segment_type=loss.segment_type,
            rows=len(samples),
            effective_tokens=loss.effective_tokens,
            reward_mean=sum(rewards) / len(rewards) if rewards else None,
            advantage_mean=(
                sum(advantages) / len(advantages) if advantages else None
            ),
            nonzero_advantage_proportion=(
                sum(1 for advantage in advantages if advantage != 0.0)
                / len(advantages)
                if advantages
                else None
            ),
            unique_confidences=len(confidences),
            accepted=sum(1 for sample in samples if sample.accepted),
            parse_failures=sum(1 for sample in samples if sample.parse_failed),
            truncated=sum(1 for sample in samples if sample.truncated),
            loss=loss.loss,
            ratio_summary=loss.ratio_summary,
            gradient_evidence=evidence,
        )


@dataclass(frozen=True)
class SegmentTokenWeights:
    """Per-token weights whose weighted sum equals the joint segment loss."""

    solve: tuple[tuple[float, ...], ...]
    scoring: tuple[tuple[float, ...], ...]
    solve_effective_tokens: int
    scoring_effective_tokens: int
    scoring_weight: float


@dataclass(frozen=True)
class SegmentUpdatePlan:
    """Everything one shared actor update needs from the two segment losses."""

    solve: SegmentLossResult
    scoring: SegmentLossResult
    joint: JointSegmentLoss
    token_weights: SegmentTokenWeights
    telemetry: tuple[SegmentUpdateTelemetry, ...]
    provenance: dict[str, object]


class SegmentUpdateAssembler:
    """Assemble the joint segment loss, token weights, and telemetry."""

    INTEGRATION_STATUS = "pilot_validation_required"
    INTEGRATION_EVIDENCE_GAP = (
        "the joint segment loss is assembled for the shared actor update, but "
        "its actor integration is validated by the training pilot; the loss "
        "value is not a gradient measurement"
    )

    def __init__(
        self,
        config: ScoringTrainingConfig | None = None,
        clip: PpoClipConfig | None = None,
        loss: SegmentTokenMeanPolicyLoss | None = None,
        combiner: JointSegmentLossCombiner | None = None,
        telemetry: SegmentUpdateTelemetryBuilder | None = None,
    ) -> None:
        self.config = config or ScoringTrainingConfig()
        self.clip = clip or PpoClipConfig()
        self.loss = loss or SegmentTokenMeanPolicyLoss(self.clip)
        self.combiner = combiner or JointSegmentLossCombiner(self.config)
        self.telemetry = telemetry or SegmentUpdateTelemetryBuilder()

    def assemble(
        self,
        solve_samples: Sequence[SegmentPolicySample],
        scoring_samples: Sequence[SegmentPolicySample],
        gradient_evidence: Sequence[SegmentGradientEvidence] | None = None,
    ) -> SegmentUpdatePlan:
        solve_samples = tuple(solve_samples)
        scoring_samples = tuple(scoring_samples)
        solve_loss = self.loss.compute(solve_samples, SegmentType.SOLVE)
        scoring_loss = self.loss.compute(scoring_samples, SegmentType.SCORING)
        joint = self.combiner.combine(solve_loss, scoring_loss)
        weights = self._token_weights(solve_samples, scoring_samples)
        evidence = self._evidence_by_segment(gradient_evidence)
        telemetry = (
            self.telemetry.build(
                solve_samples, solve_loss, evidence.get(SegmentType.SOLVE)
            ),
            self.telemetry.build(
                scoring_samples, scoring_loss, evidence.get(SegmentType.SCORING)
            ),
        )
        provenance = dict(self.config.provenance())
        provenance["loss_mode"] = "joint_token_mean"
        provenance["actor_joint_loss_integration"] = self.INTEGRATION_STATUS
        provenance["evidence_gap"] = self.INTEGRATION_EVIDENCE_GAP
        return SegmentUpdatePlan(
            solve=solve_loss,
            scoring=scoring_loss,
            joint=joint,
            token_weights=weights,
            telemetry=telemetry,
            provenance=provenance,
        )

    def _token_weights(
        self,
        solve_samples: Sequence[SegmentPolicySample],
        scoring_samples: Sequence[SegmentPolicySample],
    ) -> SegmentTokenWeights:
        solve_tokens = sum(sample.effective_tokens for sample in solve_samples)
        scoring_tokens = sum(
            sample.effective_tokens for sample in scoring_samples
        )
        weight = self.combiner.scoring_weight
        return SegmentTokenWeights(
            solve=self._weights(solve_samples, solve_tokens, 1.0),
            scoring=self._weights(scoring_samples, scoring_tokens, weight),
            solve_effective_tokens=solve_tokens,
            scoring_effective_tokens=scoring_tokens,
            scoring_weight=weight,
        )

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_zero_mask_no_token_contribution",
        ),
        relation=Relation(
            id="training.segment_loss.weights.segment_zero_mask_no_token_contribution",
            property="Masked tokens have zero weight in the shared update.",
            conditions=(Condition("domain", "Zero mask entries for any finite segment scale."),),
            mapping={
                "reward": "sample.reward",
                "tokens": "surrogates before sample.loss_mask",
            },
            tests=(
                "tests/reward/test_segment_loss.py::TestSegmentLoss::test_token_weights_reproduce_the_joint_loss_over_a_shared_update",
                "tests/reward/test_segment_loss.py::TestSegmentLoss::test_empty_scoring_segment_contributes_zero_loss_and_is_visible",
            ),
        ),
    )
    def _weights(
        self,
        samples: Sequence[SegmentPolicySample],
        effective_tokens: int,
        scale: float,
    ) -> tuple[tuple[float, ...], ...]:
        if not effective_tokens:
            return tuple(
                tuple(0.0 for _ in sample.loss_mask) for sample in samples
            )
        per_token = scale / effective_tokens
        return tuple(
            tuple(
                per_token if mask else 0.0 for mask in sample.loss_mask
            )
            for sample in samples
        )

    def _evidence_by_segment(
        self, evidence: Sequence[SegmentGradientEvidence] | None
    ) -> dict[SegmentType, SegmentGradientEvidence]:
        if not evidence:
            return {}
        by_segment: dict[SegmentType, SegmentGradientEvidence] = {}
        for item in evidence:
            if item.segment_type in by_segment:
                raise ValueError(
                    "duplicate gradient evidence for segment "
                    f"{item.segment_type.value!r}"
                )
            by_segment[item.segment_type] = item
        return by_segment


class SegmentPolicySampleBuilder:
    """Build one segment loss sample from a training row and actor logprobs."""

    def from_row(
        self,
        row: SegmentTrainingRow,
        new_logprobs: Sequence[float],
    ) -> SegmentPolicySample:
        old_logprobs = row.old_logprobs
        if old_logprobs is None:
            raise ValueError(
                "segment row has no behavior-policy old logprobs; both segments "
                "must carry their own old logprobs for the ratio"
            )
        advantage = row.advantage
        if advantage is None:
            raise ValueError(
                "segment row has no GRPO advantage; compute independent "
                "advantages before the joint update"
            )
        new_values = tuple(float(value) for value in new_logprobs)
        if len(new_values) != len(row.response_ids):
            raise ValueError(
                "new_logprobs and response_ids must have the same length: "
                f"{len(new_values)} != {len(row.response_ids)}"
            )
        return SegmentPolicySample(
            segment_type=row.segment_type,
            old_logprobs=old_logprobs,
            new_logprobs=new_values,
            advantages=(advantage,) * len(row.response_ids),
            loss_mask=row.loss_mask,
            reward=row.reward,
            advantage=advantage,
            confidence=row.diagnostics.confidence,
            accepted=row.diagnostics.accepted,
            parse_failed=row.diagnostics.parse_status is ParseStatus.FAILED,
            truncated=row.diagnostics.truncated,
        )
