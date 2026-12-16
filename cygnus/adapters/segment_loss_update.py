"""verl adapter seam for the rubric-rlcr-st joint segment loss update.

``DualSegmentBatchExpander`` (#147) produces the solve and scoring training
rows of one rollout batch. This adapter turns those rows plus the actor's new
logprobs into the joint update inputs of the shared actor:

* each segment's token-mean PPO loss over its own effective tokens,
* ``L = L_solve + lambda * L_scoring`` with ``lambda`` from the arm config,
* per-token loss weights whose weighted sum equals the joint loss, so one
  shared actor update can apply both segments without a second backward pass,
* per-segment telemetry, including an explicit gradient-norm evidence gap when
  the training stack does not report one.

The old arm never constructs this adapter: ``from_environment`` rejects any
configuration that is not the explicit ``rubric-rlcr-st`` arm, so the default
update path and its loss stay unchanged.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from cygnus.adapters.dual_segment_training import ExpandedSegmentBatch
from cygnus.reward.scoring_arm import (
    ARM_NAME,
    ScoringTrainingConfig,
    SegmentType,
)
from cygnus.reward.segment_loss import (
    GradientEvidenceStatus,
    PpoClipConfig,
    SegmentGradientEvidence,
    SegmentPolicySample,
    SegmentPolicySampleBuilder,
    SegmentUpdateAssembler,
    SegmentUpdatePlan,
)

JOINT_TOKEN_MEAN_LOSS_MODE = "joint_token_mean"


class SegmentGradientEvidenceCollector:
    """Collect per-segment gradient norms, or record the evidence gap."""

    UNAVAILABLE_REASON = (
        "the training stack did not report per-segment gradient norms; the "
        "loss value is not a gradient measurement"
    )

    def __init__(
        self,
        provider: Callable[[SegmentType], float | None] | None = None,
    ) -> None:
        self.provider = provider

    def collect(
        self,
    ) -> tuple[SegmentGradientEvidence, SegmentGradientEvidence]:
        return (
            self._evidence(SegmentType.SOLVE),
            self._evidence(SegmentType.SCORING),
        )

    def _evidence(self, segment_type: SegmentType) -> SegmentGradientEvidence:
        if self.provider is None:
            return SegmentGradientEvidence.unavailable(
                segment_type, self.UNAVAILABLE_REASON
            )
        try:
            norm = self.provider(segment_type)
        except Exception as error:
            return SegmentGradientEvidence.unavailable(
                segment_type,
                "gradient norm provider failed: "
                f"{type(error).__name__}: {error}",
            )
        if norm is None:
            return SegmentGradientEvidence.unavailable(
                segment_type,
                f"the training stack reported no gradient norm for the "
                f"{segment_type.value} segment",
            )
        return SegmentGradientEvidence(
            segment_type=segment_type,
            status=GradientEvidenceStatus.AVAILABLE,
            gradient_norm=float(norm),
        )


class SegmentLossUpdateAdapter:
    """Build the joint segment loss update inputs from expanded rows."""

    def __init__(
        self,
        config: ScoringTrainingConfig | None = None,
        clip: PpoClipConfig | None = None,
        assembler: SegmentUpdateAssembler | None = None,
        sample_builder: SegmentPolicySampleBuilder | None = None,
        evidence_collector: SegmentGradientEvidenceCollector | None = None,
    ) -> None:
        self.config = config or ScoringTrainingConfig()
        self.clip = clip or PpoClipConfig()
        self.assembler = assembler or SegmentUpdateAssembler(
            self.config, self.clip
        )
        self.sample_builder = sample_builder or SegmentPolicySampleBuilder()
        self.evidence_collector = (
            evidence_collector or SegmentGradientEvidenceCollector()
        )

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> SegmentLossUpdateAdapter:
        """Build the adapter only for the explicit rubric-rlcr-st arm."""
        arm = environ.get("CYGNUS_SCORING_ARM", "")
        if arm != ARM_NAME:
            raise ValueError(
                "the joint segment loss update activates only for the "
                f"{ARM_NAME!r} arm, got CYGNUS_SCORING_ARM={arm!r}"
            )
        mode = environ.get(
            "CYGNUS_SEGMENT_LOSS_MODE", JOINT_TOKEN_MEAN_LOSS_MODE
        )
        if mode != JOINT_TOKEN_MEAN_LOSS_MODE:
            raise ValueError(
                f"unsupported segment loss mode {mode!r}: rubric-rlcr-st "
                f"requires {JOINT_TOKEN_MEAN_LOSS_MODE!r}"
            )
        clip_ratio = float(environ.get("CYGNUS_SEGMENT_CLIP_RATIO", "0.2"))
        return cls(
            config=ScoringTrainingConfig.from_environment(environ),
            clip=PpoClipConfig(clip_ratio=clip_ratio),
        )

    def assemble(
        self,
        expanded: ExpandedSegmentBatch,
        new_logprobs: Sequence[Sequence[float]],
        gradient_evidence: Sequence[SegmentGradientEvidence] | None = None,
    ) -> SegmentUpdatePlan:
        rows = expanded.rows
        if not rows:
            raise ValueError(
                "the expanded batch has no segment rows to assemble a joint "
                "segment loss from"
            )
        logprobs = tuple(tuple(values) for values in new_logprobs)
        if len(logprobs) != len(rows):
            raise ValueError(
                "new_logprobs must have one row per expanded segment row: "
                f"{len(logprobs)} != {len(rows)}"
            )
        solve_samples: list[SegmentPolicySample] = []
        scoring_samples: list[SegmentPolicySample] = []
        for row, values in zip(rows, logprobs):
            sample = self.sample_builder.from_row(row, values)
            if sample.segment_type is SegmentType.SOLVE:
                solve_samples.append(sample)
            else:
                scoring_samples.append(sample)
        evidence = (
            tuple(gradient_evidence)
            if gradient_evidence is not None
            else self.evidence_collector.collect()
        )
        return self.assembler.assemble(
            solve_samples, scoring_samples, evidence
        )


class SegmentUpdateTelemetryFormatter:
    """Flatten one update plan into per-segment metric keys."""

    def format(self, plan: SegmentUpdatePlan) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for telemetry in plan.telemetry:
            prefix = f"segment/{telemetry.segment_type.value}"
            metrics[f"{prefix}/rows"] = telemetry.rows
            metrics[f"{prefix}/effective_tokens"] = telemetry.effective_tokens
            metrics[f"{prefix}/unique_confidences"] = (
                telemetry.unique_confidences
            )
            metrics[f"{prefix}/accepted"] = telemetry.accepted
            metrics[f"{prefix}/parse_failures"] = telemetry.parse_failures
            metrics[f"{prefix}/truncated"] = telemetry.truncated
            metrics[f"{prefix}/loss"] = telemetry.loss
            self._optional(metrics, f"{prefix}/reward_mean", telemetry.reward_mean)
            self._optional(
                metrics,
                f"{prefix}/advantage_mean",
                telemetry.advantage_mean,
            )
            self._optional(
                metrics,
                f"{prefix}/nonzero_advantage_proportion",
                telemetry.nonzero_advantage_proportion,
            )
            summary = telemetry.ratio_summary
            for name in (
                "mean_old_logprob",
                "mean_new_logprob",
                "mean_ratio",
                "min_ratio",
                "max_ratio",
                "clipped_fraction",
            ):
                self._optional(
                    metrics, f"{prefix}/{name}", getattr(summary, name)
                )
            evidence = telemetry.gradient_evidence
            metrics[f"{prefix}/gradient_norm_status"] = evidence.status.value
            if evidence.status is GradientEvidenceStatus.AVAILABLE:
                metrics[f"{prefix}/gradient_norm"] = evidence.gradient_norm
        metrics["segment/joint/loss"] = plan.joint.total
        metrics["segment/joint/solve_loss"] = plan.joint.solve_contribution
        metrics["segment/joint/scoring_loss"] = plan.joint.scoring_contribution
        metrics["segment/joint/scoring_weight"] = plan.joint.scoring_weight
        return metrics

    def _optional(
        self, metrics: dict[str, Any], key: str, value: Any
    ) -> None:
        if value is not None:
            metrics[key] = value
