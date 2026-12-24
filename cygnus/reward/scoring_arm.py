"""Domain values for the rubric-rlcr-st scoring-gradient arm.

``ScoringTrainingConfig`` is the explicit arm configuration: the arm name,
the scoring sampling parameters, the scoring loss weight, and the rubric
provenance. It rejects combinations the arm does not support (bimodal reward,
no confidence source, asynchronous or deferred scoring) at construction.

``SegmentTrajectory`` is one training trajectory of either segment type. It
carries the prompt tokens, response tokens, response mask, old logprobs, the
behavior-policy weight step, and the identity that keeps solve and scoring
rows in separate GRPO groups. ``DualSegmentSample`` pairs one solve segment
with its one-to-one scoring segment and refuses pairs that did not come from
the same question, source rollout, and behavior policy step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from cygnus.reward.model import ConfidenceSource, RewardShapeKind
from cygnus.reward.reflective import ReflectiveRubric

ARM_NAME = "rubric-rlcr-st"


class SegmentType(str, Enum):
    """Which kind of training segment a trajectory is."""

    SOLVE = "solve"
    SCORING = "scoring"


@dataclass(frozen=True)
class ScoringTrainingConfig:
    """The rubric-rlcr-st arm configuration and its run provenance."""

    arm_name: str = ARM_NAME
    scoring_temperature: float = 0.7
    scoring_top_p: float = 1.0
    scoring_loss_weight: float = 1.0
    rubric_version: str = ReflectiveRubric.VERSION
    prompt_hash: str = ""
    reward_shape: RewardShapeKind = RewardShapeKind.PAPER
    confidence_source: ConfidenceSource = ConfidenceSource.SCORING_SEGMENT
    asynchronous: bool = False
    deferred_scoring: bool = False

    def __post_init__(self) -> None:
        if self.arm_name != ARM_NAME:
            raise ValueError(
                f"arm_name must be {ARM_NAME!r}, got {self.arm_name!r}"
            )
        if not isinstance(self.reward_shape, RewardShapeKind):
            object.__setattr__(
                self, "reward_shape", RewardShapeKind(self.reward_shape)
            )
        if not isinstance(self.confidence_source, ConfidenceSource):
            object.__setattr__(
                self,
                "confidence_source",
                ConfidenceSource(self.confidence_source),
            )
        object.__setattr__(
            self, "scoring_temperature", float(self.scoring_temperature)
        )
        object.__setattr__(self, "scoring_top_p", float(self.scoring_top_p))
        object.__setattr__(
            self, "scoring_loss_weight", float(self.scoring_loss_weight)
        )
        if self.reward_shape is RewardShapeKind.BIMODAL:
            raise ValueError(
                "rubric-rlcr-st cannot be combined with the bimodal reward "
                "shape: the scoring segment is trained with the pure Brier "
                "term, which has a different optimal confidence report"
            )
        if self.confidence_source is not ConfidenceSource.SCORING_SEGMENT:
            raise ValueError(
                "rubric-rlcr-st requires confidence_source='scoring_segment', "
                f"got {self.confidence_source.value!r}"
            )
        if self.asynchronous or self.deferred_scoring:
            raise ValueError(
                "rubric-rlcr-st supports only synchronous scoring training: "
                "asynchronous or deferred scoring cannot provide the same "
                "behavior-policy old logprobs for both segments"
            )
        if self.scoring_temperature != 0.7:
            raise ValueError(
                "rubric-rlcr-st fixes scoring temperature at 0.7 (sampling, "
                f"not greedy), got {self.scoring_temperature!r}"
            )
        if self.scoring_top_p != 1.0:
            raise ValueError(
                "rubric-rlcr-st fixes scoring top_p at 1.0, got "
                f"{self.scoring_top_p!r}"
            )
        if self.scoring_loss_weight != 1.0:
            raise ValueError(
                "rubric-rlcr-st fixes the scoring loss weight at 1.0, got "
                f"{self.scoring_loss_weight!r}"
            )
        if not self.rubric_version:
            raise ValueError("rubric_version must not be empty")
        if not self.prompt_hash:
            object.__setattr__(
                self, "prompt_hash", ReflectiveRubric().template_hash()
            )

    def scoring_sampling_params(self, max_tokens: int = 2048) -> dict[str, Any]:
        """The sampling parameters of the scoring segment generation."""
        return {
            "temperature": self.scoring_temperature,
            "top_p": self.scoring_top_p,
            "top_k": -1,
            "max_tokens": int(max_tokens),
            "logprobs": True,
        }

    def provenance(self) -> dict[str, Any]:
        """The run provenance this arm records."""
        return {
            "arm": self.arm_name,
            "rubric_version": self.rubric_version,
            "prompt_hash": self.prompt_hash,
            "scoring_temperature": self.scoring_temperature,
            "scoring_top_p": self.scoring_top_p,
            "scoring_loss_weight": self.scoring_loss_weight,
        }

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> ScoringTrainingConfig:
        """Build the arm configuration from the launcher's environment."""
        arm = environ.get("CYGNUS_SCORING_ARM") or ARM_NAME
        trainer_mode = environ.get("CYGNUS_TRAINER_MODE", "sync")
        deferred = str(
            environ.get("CYGNUS_DEFERRED_SCORING") or ""
        ).strip().lower()
        return cls(
            arm_name=arm,
            scoring_temperature=float(
                environ.get("CYGNUS_SCORING_TEMPERATURE", "0.7")
            ),
            scoring_top_p=float(environ.get("CYGNUS_SCORING_TOP_P", "1.0")),
            scoring_loss_weight=float(
                environ.get("CYGNUS_SCORING_LOSS_WEIGHT", "1.0")
            ),
            rubric_version=cls._rubric_version(environ),
            prompt_hash=cls._prompt_hash(environ),
            reward_shape=cls._reward_shape(environ),
            confidence_source=cls._confidence_source(environ),
            asynchronous=trainer_mode != "sync",
            deferred_scoring=deferred in {"1", "true", "yes", "on"},
        )

    @staticmethod
    def _rubric_version(environ: Mapping[str, str]) -> str:
        expected = ReflectiveRubric.VERSION
        raw = environ.get("CYGNUS_RUBRIC_VERSION")
        if raw is None:
            return expected
        if raw != expected:
            raise ValueError(
                "CYGNUS_RUBRIC_VERSION must match the reflective rubric "
                f"version {expected!r}; got {raw!r}"
            )
        return raw

    @staticmethod
    def _prompt_hash(environ: Mapping[str, str]) -> str:
        expected = ReflectiveRubric().template_hash()
        raw = environ.get("CYGNUS_SCORING_PROMPT_HASH")
        if raw is None:
            return expected
        if raw != expected:
            raise ValueError(
                "CYGNUS_SCORING_PROMPT_HASH must match the reflective rubric "
                f"template hash {expected!r}; got {raw!r}"
            )
        return raw

    @staticmethod
    def _reward_shape(environ: Mapping[str, str]) -> RewardShapeKind:
        raw = environ.get("CYGNUS_REWARD_SHAPE")
        if raw is None:
            return RewardShapeKind.PAPER
        try:
            return RewardShapeKind(raw)
        except ValueError:
            allowed = ", ".join(kind.value for kind in RewardShapeKind)
            raise ValueError(
                "CYGNUS_REWARD_SHAPE must be one of "
                f"{allowed}; got {raw!r}"
            ) from None

    @staticmethod
    def _confidence_source(environ: Mapping[str, str]) -> ConfidenceSource:
        raw = environ.get("CYGNUS_CONFIDENCE_SOURCE")
        if raw is None:
            return ConfidenceSource.SCORING_SEGMENT
        try:
            return ConfidenceSource(raw)
        except ValueError:
            allowed = ", ".join(
                source.value for source in ConfidenceSource
            )
            raise ValueError(
                "CYGNUS_CONFIDENCE_SOURCE must be one of "
                f"{allowed}; got {raw!r}"
            ) from None


@dataclass(frozen=True)
class SegmentTrajectory:
    """One solve or scoring trajectory with everything its update needs."""

    segment_type: SegmentType
    question_group: str
    source_rollout_id: str
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    response_mask: tuple[int, ...]
    old_logprobs: tuple[float, ...] | None = None
    weight_step: int | None = None
    prompt_hash: str | None = None
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.segment_type, SegmentType):
            object.__setattr__(
                self, "segment_type", SegmentType(self.segment_type)
            )
        if not self.question_group:
            raise ValueError("question_group must not be empty")
        if not self.source_rollout_id:
            raise ValueError("source_rollout_id must not be empty")
        prompt_ids = tuple(int(token) for token in self.prompt_ids)
        response_ids = tuple(int(token) for token in self.response_ids)
        response_mask = tuple(int(flag) for flag in self.response_mask)
        object.__setattr__(self, "prompt_ids", prompt_ids)
        object.__setattr__(self, "response_ids", response_ids)
        object.__setattr__(self, "response_mask", response_mask)
        if len(response_mask) != len(response_ids):
            raise ValueError(
                "response_mask and response_ids must have the same length: "
                f"{len(response_mask)} != {len(response_ids)}"
            )
        if any(flag not in (0, 1) for flag in response_mask):
            raise ValueError("response_mask entries must be 0 or 1")
        if self.old_logprobs is not None:
            old_logprobs = tuple(float(value) for value in self.old_logprobs)
            if len(old_logprobs) != len(response_ids):
                raise ValueError(
                    "old_logprobs and response_ids must have the same length: "
                    f"{len(old_logprobs)} != {len(response_ids)}"
                )
            if not all(math.isfinite(value) for value in old_logprobs):
                raise ValueError("old_logprobs must be finite")
            object.__setattr__(self, "old_logprobs", old_logprobs)
        if self.weight_step is not None:
            object.__setattr__(self, "weight_step", int(self.weight_step))
        object.__setattr__(self, "truncated", bool(self.truncated))

    @property
    def training_uid(self) -> str:
        """The GRPO group key: one group per question and segment type."""
        return f"{self.question_group}:{self.segment_type.value}"

    @property
    def effective_tokens(self) -> int:
        """How many response tokens enter the segment's loss."""
        return sum(self.response_mask)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_type": self.segment_type.value,
            "question_group": self.question_group,
            "source_rollout_id": self.source_rollout_id,
            "prompt_ids": list(self.prompt_ids),
            "response_ids": list(self.response_ids),
            "response_mask": list(self.response_mask),
            "old_logprobs": (
                None
                if self.old_logprobs is None
                else list(self.old_logprobs)
            ),
            "weight_step": self.weight_step,
            "prompt_hash": self.prompt_hash,
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SegmentTrajectory:
        return cls(
            segment_type=SegmentType(payload["segment_type"]),
            question_group=str(payload["question_group"]),
            source_rollout_id=str(payload["source_rollout_id"]),
            prompt_ids=tuple(payload["prompt_ids"]),
            response_ids=tuple(payload["response_ids"]),
            response_mask=tuple(payload["response_mask"]),
            old_logprobs=(
                None
                if payload.get("old_logprobs") is None
                else tuple(payload["old_logprobs"])
            ),
            weight_step=payload.get("weight_step"),
            prompt_hash=payload.get("prompt_hash"),
            truncated=bool(payload.get("truncated", False)),
        )


@dataclass(frozen=True)
class DualSegmentSample:
    """One solve segment paired with its one-to-one scoring segment."""

    solve: SegmentTrajectory
    scoring: SegmentTrajectory

    def __post_init__(self) -> None:
        if self.solve.segment_type is not SegmentType.SOLVE:
            raise ValueError("the solve trajectory must have segment_type=solve")
        if self.scoring.segment_type is not SegmentType.SCORING:
            raise ValueError(
                "the scoring trajectory must have segment_type=scoring"
            )
        if self.solve.question_group != self.scoring.question_group:
            raise ValueError(
                "solve and scoring segments must share one question_group: "
                f"{self.solve.question_group!r} != "
                f"{self.scoring.question_group!r}"
            )
        if self.solve.source_rollout_id != self.scoring.source_rollout_id:
            raise ValueError(
                "the scoring segment must point at its source_rollout_id: "
                f"{self.scoring.source_rollout_id!r} != "
                f"{self.solve.source_rollout_id!r}"
            )
        if (
            self.solve.weight_step is None
            or self.scoring.weight_step is None
        ):
            raise ValueError(
                "solve and scoring segments must both record the same "
                "behavior policy step: "
                f"{self.solve.weight_step!r} and "
                f"{self.scoring.weight_step!r}"
            )
        if self.solve.weight_step != self.scoring.weight_step:
            raise ValueError(
                "solve and scoring segments must come from the same behavior "
                f"policy step: {self.solve.weight_step!r} != "
                f"{self.scoring.weight_step!r}"
            )

    @property
    def weight_step(self) -> int:
        return self.solve.weight_step
