"""Domain values for the reward entry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ParseStatus(str, Enum):
    """How a confidence value was obtained."""

    SUCCESS = "success"
    REASKED_SUCCESS = "reasked_success"
    IMPUTED = "imputed"
    NOT_APPLICABLE = "not_applicable"
    FAILED = "failed"


class ConfidenceSource(str, Enum):
    """Where the confidence in the Brier term comes from."""

    SCORING_SEGMENT = "scoring_segment"
    ROLLOUT_TAG = "rollout_tag"
    NONE = "none"


class RewardShapeKind(str, Enum):
    """Which reward shape turns format, outcome, and confidence into a reward."""

    PAPER = "paper"
    BIMODAL = "bimodal"


@dataclass(frozen=True)
class RolloutRecord:
    """One rollout to be scored.

    ``solve_segment`` is the policy output for the problem. It is kept as
    generated; the reward entry must not rewrite it.
    """

    rollout_id: str
    group_id: str
    question: str
    solve_segment: str
    gold_answer: str


@dataclass(frozen=True)
class RewardConfig:
    """Which confidence source and reward shape the reward entry uses."""

    confidence_source: ConfidenceSource = ConfidenceSource.SCORING_SEGMENT
    reward_shape: RewardShapeKind = RewardShapeKind.PAPER
    reward_tau: float = 0.2

    def __post_init__(self) -> None:
        if not isinstance(self.confidence_source, ConfidenceSource):
            object.__setattr__(
                self,
                "confidence_source",
                ConfidenceSource(self.confidence_source),
            )
        if not isinstance(self.reward_shape, RewardShapeKind):
            object.__setattr__(
                self,
                "reward_shape",
                RewardShapeKind(self.reward_shape),
            )
        if not isinstance(self.reward_tau, float):
            object.__setattr__(self, "reward_tau", float(self.reward_tau))
        if not self.reward_tau > 0.0:
            raise ValueError(
                f"reward_tau must be positive, got {self.reward_tau!r}"
            )
        if (
            self.reward_shape is RewardShapeKind.BIMODAL
            and self.confidence_source is ConfidenceSource.NONE
        ):
            raise ValueError(
                "reward_shape='bimodal' needs a confidence source, but "
                "confidence_source='none' provides none: the confidence gate "
                "has nothing to gate on"
            )

    @property
    def format_variant(self) -> str:
        if self.confidence_source is ConfidenceSource.ROLLOUT_TAG:
            return "tabc"
        return "ta"

    @property
    def brier_coefficient(self) -> float:
        if self.confidence_source is ConfidenceSource.NONE:
            return 0.0
        return 0.5


@dataclass(frozen=True)
class Diagnostic:
    """Per-rollout facts used by the reward and by the calibration report."""

    rollout_id: str
    format: int
    outcome: int
    confidence: float | None
    parse_status: ParseStatus
    # The paper formula's report quantity: ``1 - (outcome - confidence) ** 2``.
    # It is independent of the reward shape that composed the reward, so
    # offline analysis can compare runs across shapes.
    brier_term: float
    # The shape that composed the reward, and the shape's own terms. The paper
    # shape reports ``"paper"`` and leaves both terms ``None``.
    reward_shape: str = "paper"
    gate: float | None = None
    shape_term: float | None = None
