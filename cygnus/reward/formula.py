"""The paper-code reward formula without the math-verify dependency.

``RewardFormula`` only composes the Brier term and the paper reward shape. It
lives in its own module so the versioned scoring request and arm provenance
can be imported without pulling in the math-verify verifier.
"""

from __future__ import annotations


class RewardFormula:
    """The Brier term and the reward composition from the paper code."""

    def brier_term(self, outcome: int, confidence: float) -> float:
        """Return ``1 - (outcome - confidence) ** 2``."""
        return 1.0 - (float(outcome) - float(confidence)) ** 2

    def compose(
        self,
        format_valid: bool,
        outcome: int,
        brier: float,
        brier_coefficient: float,
    ) -> float:
        """Compose the paper-code reward.

        Format failure zeroes all three terms. The outcome term and the Brier
        term are already zero in that case, so the reward is zero.
        """
        if not format_valid:
            return 0.0
        return 0.5 + 0.5 * float(outcome) + brier_coefficient * brier
