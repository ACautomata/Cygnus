"""Reward shapes: how format, outcome, and confidence compose into a reward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cygnus.reward.model import RewardConfig
from cygnus.reward.rules import RewardFormula


@dataclass(frozen=True)
class ShapeComposition:
    """One reward value plus the terms it was composed from.

    ``brier_term`` is the paper formula's report quantity. It is meaningful
    on its own and does not depend on the shape that produced the reward.
    ``shape_term`` and ``gate`` are ``None`` for the paper shape.
    """

    reward: float
    brier_term: float
    shape_term: float | None
    gate: float | None


class RewardShape(Protocol):
    """Turns a format verdict, an outcome, and a confidence into a reward."""

    def compose(
        self,
        format_valid: bool,
        outcome: int,
        confidence: float | None,
    ) -> ShapeComposition: ...


class PaperRewardShape:
    """The paper-code shape: ``0.5 + 0.5 * outcome + coefficient * brier``."""

    def __init__(
        self, brier_coefficient: float, formula: RewardFormula
    ) -> None:
        self.brier_coefficient = brier_coefficient
        self.formula = formula

    def compose(
        self,
        format_valid: bool,
        outcome: int,
        confidence: float | None,
    ) -> ShapeComposition:
        if not format_valid:
            return ShapeComposition(
                reward=0.0, brier_term=0.0, shape_term=None, gate=None
            )
        brier_term = 0.0
        if confidence is not None and self.brier_coefficient > 0.0:
            brier_term = self.formula.brier_term(outcome, confidence)
        return ShapeComposition(
            reward=self.formula.compose(
                format_valid,
                outcome,
                brier_term,
                self.brier_coefficient,
            ),
            brier_term=brier_term,
            shape_term=None,
            gate=None,
        )


class RewardShapeSelector:
    """Picks the reward shape configured for a run.

    Only the paper shape exists today. The bimodal shape (spec #89, ticket T4)
    adds its branch here, keyed by ``RewardConfig.reward_shape``.
    """

    def select(
        self, config: RewardConfig, formula: RewardFormula
    ) -> RewardShape:
        return PaperRewardShape(config.brier_coefficient, formula)
