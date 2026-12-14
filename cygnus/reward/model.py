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
    """Which confidence source the reward entry uses."""

    confidence_source: ConfidenceSource = ConfidenceSource.SCORING_SEGMENT

    def __post_init__(self) -> None:
        if not isinstance(self.confidence_source, ConfidenceSource):
            object.__setattr__(
                self,
                "confidence_source",
                ConfidenceSource(self.confidence_source),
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
