"""Reward shapes: how format, outcome, and confidence compose into a reward."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.model import MAX_REWARD_TAU, RewardConfig, RewardShapeKind
from cygnus.reward.formula import RewardFormula

# Bimodal corner geometry (spec #89). The four corners, in descending order,
# are fixed; these are the quantities derived from them.
#   D_c = correct peak - underestimation trough
BIMODAL_CORRECT_PREMIUM = 0.8
#   D_w = self-aware peak - overconfidence trough
BIMODAL_WRONG_PENALTY = 1.25
# Bayes act: reporting q = 1 is optimal iff p > p* = D_w / (D_c + D_w).
# It depends only on the trough depths, not on the peak heights or on tau.
BIMODAL_DECISION_THRESHOLD = BIMODAL_WRONG_PENALTY / (
    BIMODAL_CORRECT_PREMIUM + BIMODAL_WRONG_PENALTY
)
# The gate value at which the correct premium crosses zero:
#   Δ(s) = (D_c + D_w) * s - (self-aware peak - underestimation trough)
# with self-aware peak - underestimation trough = 1.3 - 0.7 = 0.6.
BIMODAL_PREMIUM_ZERO_GATE = 0.6 / (
    BIMODAL_CORRECT_PREMIUM + BIMODAL_WRONG_PENALTY
)
# p* + s*, the sum the spec reports next to p* and s*. It equals 1 if and only
# if the two peaks are equal; here they are 1.5 and 1.3, so it is the documented
# 1.85 / 2.05 = 0.90244..., not an identity.
BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE = (
    BIMODAL_DECISION_THRESHOLD + BIMODAL_PREMIUM_ZERO_GATE
)
# The confidence at which the harm zone starts, i.e. where R(wrong) overtakes
# R(correct). It is the q solving s(q) = s* for the default gate (theta = 0.5,
# tau = 0.2). No closed form in elementary terms, so it was solved numerically:
# bisection on ``ConfidenceGate().evaluate`` over [0, 1] to double precision,
# then pinned here. ``s(0.35303455250077692) == s*`` to within 3e-17.
BIMODAL_HARM_ZONE_BOUNDARY = 0.35303455250077692
# The paper shape's Brier weight. ``shape_term`` is the bimodal reward minus the
# paper reward at the same outcome and confidence, so the two arms compare
# column by column against this weight.
PAPER_BRIER_COEFFICIENT = 0.5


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

    name: str

    def compose(
        self,
        format_valid: bool,
        outcome: int,
        confidence: float | None,
    ) -> ShapeComposition: ...


class PaperRewardShape:
    """The paper-code shape: ``0.5 + 0.5 * outcome + coefficient * brier``."""

    name = "paper"

    def __init__(
        self, brier_coefficient: float, formula: RewardFormula
    ) -> None:
        self.brier_coefficient = brier_coefficient
        self.formula = formula

    @check(
        Lean(project="cygnus", module="Frontier.Layers.Protocol", theorem="Frontier.rewardOf_false"),
        relation=Relation(
            id="confidence.paper_invalid",
            property="Invalid paper reward is zero.",
            conditions=(Condition("domain", "format_valid=False"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.mech_reward_ge_half_of_format_valid"),
        relation=Relation(
            id="confidence.paper_floor",
            property="Valid reward is at least one half.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], valid format and coefficient 1/2"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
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


@dataclass(frozen=True)
class BimodalCorners:
    """The four reward corners of the bimodal shape.

    They are strictly descending: the correct peak, the self-aware peak (wrong
    but unsure), the underestimation trough (correct but unsure), and the
    overconfidence trough (wrong but sure).
    """

    correct_peak: float = 1.5
    self_aware_peak: float = 1.3
    underestimation_trough: float = 0.7
    overconfidence_trough: float = 0.05

    def __post_init__(self) -> None:
        values = (
            self.correct_peak,
            self.self_aware_peak,
            self.underestimation_trough,
            self.overconfidence_trough,
        )
        if not all(
            earlier > later for earlier, later in zip(values, values[1:])
        ):
            raise ValueError(
                "bimodal corners must be strictly descending, got "
                f"{values!r}"
            )

    @property
    def correct_premium(self) -> float:
        """D_c: what confidence buys on the correct branch."""
        return self.correct_peak - self.underestimation_trough

    @property
    def wrong_penalty(self) -> float:
        """D_w: what confidence costs on the wrong branch."""
        return self.self_aware_peak - self.overconfidence_trough


class ConfidenceGate:
    """The logistic gate ``s(q)`` joining the bimodal corners.

    ``s(q) = (σ((q − θ)/τ) − σ(−θ/τ)) / (σ((1 − θ)/τ) − σ(−θ/τ))`` with
    ``θ`` the semantic midpoint (0.5: "I believe I am more likely right than
    not") and ``τ`` the transition width. The gate is strictly increasing on
    ``[0, 1]`` and takes the endpoints exactly: ``s(0) = 0`` and ``s(1) = 1``.

    ``τ`` must be a finite width no wider than the interval it normalises
    (``MAX_REWARD_TAU``); see that constant for why the bound exists. The
    kernel already enforces it in ``RewardConfig``, and the gate re-checks it
    so a gate built directly cannot divide by a zero normaliser.
    """

    def __init__(self, midpoint: float = 0.5, tau: float = 0.2) -> None:
        if not 0.0 < tau <= MAX_REWARD_TAU:
            raise ValueError(
                "tau must be a finite width in (0, "
                f"{MAX_REWARD_TAU}], got {tau!r}"
            )
        self.midpoint = float(midpoint)
        self.tau = float(tau)
        self.lower = self._logistic(-self.midpoint / self.tau)
        self.upper = self._logistic(
            (1.0 - self.midpoint) / self.tau
        )

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.gate_mem_unit"),
        relation=Relation(
            id="confidence.gate_range",
            property="Normalized gate lies in [0,1].",
            conditions=(Condition("domain", "0 < midpoint < 1, positive tau, finite nonzero normalization, confidence in [0,1]"),),
            mapping={"\u03b8": "midpoint", "\u03c4": "tau", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.gate_one"),
        relation=Relation(
            id="confidence.gate_high",
            property="Upper endpoint is one.",
            conditions=(Condition("domain", "0 < midpoint < 1, positive tau, finite nonzero normalization, confidence=1"),),
            mapping={"\u03b8": "midpoint", "\u03c4": "tau", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.gate_zero"),
        relation=Relation(
            id="confidence.gate_low",
            property="Lower endpoint is zero.",
            conditions=(Condition("domain", "0 < midpoint < 1, positive tau, finite nonzero normalization, confidence=0"),),
            mapping={"\u03b8": "midpoint", "\u03c4": "tau", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    def evaluate(self, confidence: float) -> float:
        """Map a confidence in [0, 1] to its gate value in [0, 1]."""
        # The two endpoints are exact by construction. The arithmetic below
        # already yields them bit-for-bit (the numerator and denominator are
        # built from the same logistic calls), but the branches state the
        # contract instead of relying on rounding.
        if confidence == 0.0:
            return 0.0
        if confidence == 1.0:
            return 1.0
        numerator = (
            self._logistic((confidence - self.midpoint) / self.tau)
            - self.lower
        )
        return numerator / (self.upper - self.lower)

    def _logistic(self, value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exponent = math.exp(value)
        return exponent / (1.0 + exponent)


class BimodalRewardShape:
    """The bimodal shape: two peaks joined by the confidence gate.

    ``R(correct, q) = trough + D_c * s(q)`` and
    ``R(wrong, q) = self-aware peak - D_w * s(q)``. Each branch is written as
    the convex combination of its two corners, so the corners are bit-exact
    (the forms are the same lines as ``0.7 + 0.8 * s`` and ``1.3 - 1.25 * s``).

    ``shape_term`` is the reward minus the paper shape's reward for the same
    outcome and confidence (paper reward ``0.5 + 0.5 * outcome + 0.5 * brier``,
    through the same formula object), so the two arms stay comparable. A
    format failure zeroes every term, as the paper shape does.

    A format-valid rollout always carries a confidence under every supported
    source: the scoring-segment source imputes a failed parse from the group
    mean (0.5 when no rollout in the group produced one), and the rollout-tag
    source's ``tabc`` format gate rejects an unparsable tag before the shape is
    asked. ``compose`` raising on a missing confidence therefore reports an
    internal invariant violation rather than a data condition; inventing a
    neutral gate for it would fabricate evidence the shape cannot define.
    """

    name = "bimodal"

    def __init__(
        self,
        corners: BimodalCorners,
        gate: ConfidenceGate,
        formula: RewardFormula,
        paper_brier_coefficient: float = PAPER_BRIER_COEFFICIENT,
    ) -> None:
        self.corners = corners
        self.gate = gate
        self.formula = formula
        # The weight the paper reference uses for ``shape_term``. The selector
        # injects the run's own Brier coefficient, so the comparison is against
        # the paper arm actually in use rather than a fixed internal constant.
        self.paper_brier_coefficient = paper_brier_coefficient

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.bimodalRewardOf_one_one"),
        relation=Relation(
            id="confidence.corner_11",
            property="Reproduce the default bimodal corner.",
            conditions=(Condition("domain", "Valid format, ADR-0007 corners, positive tau, outcome=1, confidence=1"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.bimodalRewardOf_one_zero"),
        relation=Relation(
            id="confidence.corner_10",
            property="Reproduce the default bimodal corner.",
            conditions=(Condition("domain", "Valid format, ADR-0007 corners, positive tau, outcome=1, confidence=0"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.bimodalRewardOf_zero_one"),
        relation=Relation(
            id="confidence.corner_01",
            property="Reproduce the default bimodal corner.",
            conditions=(Condition("domain", "Valid format, ADR-0007 corners, positive tau, outcome=0, confidence=1"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.bimodalRewardOf_zero_zero"),
        relation=Relation(
            id="confidence.corner_00",
            property="Reproduce the default bimodal corner.",
            conditions=(Condition("domain", "Valid format, ADR-0007 corners, positive tau, outcome=0, confidence=0"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    def compose(
        self,
        format_valid: bool,
        outcome: int,
        confidence: float | None,
    ) -> ShapeComposition:
        if not format_valid:
            return ShapeComposition(
                reward=0.0, brier_term=0.0, shape_term=0.0, gate=None
            )
        if confidence is None:
            raise ValueError(
                "the bimodal shape needs a confidence value: its reward is "
                "defined through the confidence gate"
            )
        if outcome not in (0, 1):
            raise ValueError(f"outcome must be 0 or 1, got {outcome!r}")

        gate = self.gate.evaluate(confidence)
        if outcome == 1:
            reward = (
                (1.0 - gate) * self.corners.underestimation_trough
                + gate * self.corners.correct_peak
            )
        else:
            reward = (
                (1.0 - gate) * self.corners.self_aware_peak
                + gate * self.corners.overconfidence_trough
            )
        brier_term = self.formula.brier_term(outcome, confidence)
        paper_reward = self.formula.compose(
            True, outcome, brier_term, self.paper_brier_coefficient
        )
        return ShapeComposition(
            reward=reward,
            brier_term=brier_term,
            shape_term=reward - paper_reward,
            gate=gate,
        )


class RewardShapeSelector:
    """Picks the reward shape configured for a run."""

    def select(
        self, config: RewardConfig, formula: RewardFormula
    ) -> RewardShape:
        if config.reward_shape is RewardShapeKind.BIMODAL:
            return BimodalRewardShape(
                BimodalCorners(),
                ConfidenceGate(tau=config.reward_tau),
                formula,
                paper_brier_coefficient=config.brier_coefficient,
            )
        return PaperRewardShape(config.brier_coefficient, formula)
