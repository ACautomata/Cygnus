"""The paper-code reward formula without the math-verify dependency.

``RewardFormula`` only composes the Brier term and the paper reward shape. It
lives in its own module so the versioned scoring request and arm provenance
can be imported without pulling in the math-verify verifier.
"""

from __future__ import annotations

from microscopium import Condition, Lean, Relation, check

_REWARD_IDENTITY = Lean(
    project="cygnus",
    module="Frontier.Bridge.RewardIdentity",
    theorem="Frontier.est_reward_simplify_of_valid",
)
_BINARY_OUTCOME = Condition("domain", "outcome in {0, 1}")
_IDENTITY_TESTS = (
    "tests/reward/test_reward_identity.py::TestRewardIdentity::test_valid_reward_identity",
)


class RewardFormula:
    """The Brier term and the reward composition from the paper code."""

    @check(
        _REWARD_IDENTITY,
        relation=Relation(
            id="reward.brier_term",
            property="Supplies the intermediate 1 - (c - q)^2 to compose.",
            conditions=(_BINARY_OUTCOME,),
            mapping={"c": "outcome", "q": "confidence"},
            tests=_IDENTITY_TESTS,
        ),
    )
    def brier_term(self, outcome: int, confidence: float) -> float:
        """Return ``1 - (outcome - confidence) ** 2``."""
        return 1.0 - (float(outcome) - float(confidence)) ** 2

    @check(
        _REWARD_IDENTITY,
        relation=Relation(
            id="reward.compose",
            property="With brier_term, the rational reward simplifies to 1 + c*q - q^2/2.",
            conditions=(
                Condition("branch", "format_valid is True"),
                _BINARY_OUTCOME,
                Condition("input", "brier == brier_term(outcome, confidence)"),
                Condition("coefficient", "brier_coefficient == 0.5"),
            ),
            mapping={
                "branch": "format_valid == True",
                "c": "outcome",
                "q": "confidence used by brier_term",
                "1 - (c - q)^2": "brier",
                "1/2 (Brier weight)": "brier_coefficient",
            },
            tests=_IDENTITY_TESTS,
        ),
    )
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
