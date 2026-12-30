"""Exact rational conditional Brier risk and expected paper-code reward."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Callable

from microscopium import Condition, Lean, Relation, check

from cygnus.audit.model import (
    AuditDeclarationError,
    EnvironmentKind,
    JointWitness,
    SolveSegment,
)


class RewardShapeKind(Enum):
    PAPER_CODE = "paper_code"
    PAPER_EQ8 = "paper_eq8"


@dataclass(frozen=True)
class RewardSpec:
    """The reward shape declared for the witness audit."""

    kind: RewardShapeKind
    format_valid: bool = True
    brier_coefficient: Fraction = Fraction(1, 2)

    def __post_init__(self) -> None:
        if self.brier_coefficient < 0:
            raise AuditDeclarationError("brier_coefficient must be nonnegative")

    @check(
        Lean(project="cygnus", module="Frontier.Layers.Protocol", theorem="Frontier.rewardOf_true"),
        relation=Relation(
            id="confidence.audit_paper",
            property="Evaluate valid paper reward.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], valid PAPER_CODE and coefficient 1/2"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/audit/test_information_audit_cli.py::TestInformationAuditCli::test_cli_runs_stochastic_latent_witness_and_preserves_brier_properness",
            ),
        ),
    )
    def evaluate(self, outcome: int, confidence: Fraction) -> Fraction:
        if not self.format_valid:
            return Fraction(0)
        brier = Fraction(1) - (Fraction(outcome) - confidence) ** 2
        if self.kind is RewardShapeKind.PAPER_CODE:
            return Fraction(1, 2) + Fraction(outcome, 2) + self.brier_coefficient * brier
        if self.kind is RewardShapeKind.PAPER_EQ8:
            return Fraction(outcome) - (Fraction(outcome) - confidence) ** 2
        raise AuditDeclarationError(f"unknown reward shape: {self.kind!r}")


@dataclass(frozen=True)
class ConditionalCorrectness:
    """Outcome semantics conditioned on the information state."""

    kind: str
    symbol: str
    value: Fraction
    variance: Fraction

    def as_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "symbol": self.symbol,
            "value": str(self.value),
            "variance": str(self.variance),
        }


@dataclass(frozen=True)
class SliceEvaluation:
    """Exact conditional risk and expected reward inside one ``y`` slice."""

    segment_id: str
    atom_weight: Fraction
    confidence: Fraction
    correctness: ConditionalCorrectness
    conditional_brier_risk: Fraction
    minimum_brier_risk: Fraction
    expected_reward: Fraction
    optimal_expected_reward: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "atom_weight": str(self.atom_weight),
            "confidence": str(self.confidence),
            "conditional_correctness": self.correctness.as_dict(),
            "conditional_brier_risk": str(self.conditional_brier_risk),
            "minimum_brier_risk": str(self.minimum_brier_risk),
            "expected_reward": str(self.expected_reward),
            "optimal_expected_reward": str(self.optimal_expected_reward),
        }


@dataclass(frozen=True)
class AuditSummary:
    """Exact totals and per-slice evaluations for one witness."""

    environment_kind: EnvironmentKind
    conditional_rate_symbol: str
    marginal_correctness_rate: Fraction
    expected_confidence: Fraction
    expected_brier_risk: Fraction
    minimum_expected_brier_risk: Fraction
    expected_reward: Fraction
    optimal_expected_reward: Fraction
    slices: tuple[SliceEvaluation, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "marginal_correctness_rate": str(self.marginal_correctness_rate),
            "expected_confidence": str(self.expected_confidence),
            "expected_brier_risk": str(self.expected_brier_risk),
            "minimum_expected_brier_risk": str(self.minimum_expected_brier_risk),
            "expected_reward": str(self.expected_reward),
            "optimal_expected_reward": str(self.optimal_expected_reward),
            "by_information_state": {
                item.segment_id: item.as_dict() for item in self.slices
            },
        }


class JointExpectationEvaluator:
    """Enumerates the finite joint law exactly with rational arithmetic."""

    @check(
        Lean(project="cygnus", module="Frontier.Audit.InformationState", theorem="Frontier.audit_cond_brier_risk_decomp"),
        relation=Relation(
            id="confidence.conditional_risk",
            property="Separate conditional variance and squared calibration error.",
            conditions=(Condition("domain", "Finite normalized law and reports fixed within segment"),),
            mapping={"Y": "segment_id", "C": "binary outcome", "q": "atom.confidence.value"},
            tests=(
                "tests/audit/test_information_audit_cli.py::TestInformationAuditCli::test_cli_runs_stochastic_latent_witness_and_preserves_brier_properness",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Audit.InformationState", theorem="Frontier.audit_paper_reward_cond_decomp"),
        relation=Relation(
            id="confidence.conditional_reward",
            property="Conditional paper reward uses the same risk decomposition.",
            conditions=(Condition("domain", "Finite segment law, valid paper branch with coefficient 1/2"),),
            mapping={"Y": "segment_id", "C": "binary outcome", "q": "atom.confidence.value"},
            tests=(
                "tests/audit/test_information_audit_cli.py::TestInformationAuditCli::test_cli_runs_stochastic_latent_witness_and_preserves_brier_properness",
            ),
        ),
    )
    def evaluate(
        self, witness: JointWitness, reward: RewardSpec
    ) -> AuditSummary:
        slices: list[SliceEvaluation] = []
        for atom in witness.distribution.atoms:
            segment_id = atom.segment.segment_id
            confidence = atom.confidence.value
            correctness = self._conditional_correctness(witness, segment_id)
            risk = (
                correctness.value * (1 - confidence) ** 2
                + (1 - correctness.value) * confidence ** 2
            )
            min_risk = correctness.variance
            exp_reward = (
                correctness.value * reward.evaluate(1, confidence)
                + (1 - correctness.value) * reward.evaluate(0, confidence)
            )
            opt_reward = (
                correctness.value * reward.evaluate(1, correctness.value)
                + (1 - correctness.value) * reward.evaluate(0, correctness.value)
            )
            slices.append(
                SliceEvaluation(
                    segment_id=segment_id,
                    atom_weight=atom.weight,
                    confidence=confidence,
                    correctness=correctness,
                    conditional_brier_risk=risk,
                    minimum_brier_risk=min_risk,
                    expected_reward=exp_reward,
                    optimal_expected_reward=opt_reward,
                )
            )

        def total(select: Callable[[SliceEvaluation], Fraction]) -> Fraction:
            return sum(
                (item.atom_weight * select(item) for item in slices), Fraction(0)
            )

        return AuditSummary(
            environment_kind=witness.kind,
            conditional_rate_symbol=(
                "c_det(F_solve)"
                if witness.kind is EnvironmentKind.DETERMINISTIC_VERIFIER
                else "p_cond(F_solve) = P(C=1 | F_solve)"
            ),
            marginal_correctness_rate=total(lambda s: s.correctness.value),
            expected_confidence=total(lambda s: s.confidence),
            expected_brier_risk=total(lambda s: s.conditional_brier_risk),
            minimum_expected_brier_risk=total(lambda s: s.minimum_brier_risk),
            expected_reward=total(lambda s: s.expected_reward),
            optimal_expected_reward=total(lambda s: s.optimal_expected_reward),
            slices=tuple(slices),
        )

    @staticmethod
    def _conditional_correctness(
        witness: JointWitness, segment_id: str
    ) -> ConditionalCorrectness:
        if witness.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            assert witness.verifier is not None
            outcome = witness.verifier.outcome(SolveSegment(segment_id))
            return ConditionalCorrectness(
                kind="deterministic_outcome",
                symbol=f"c_det({witness.information_state.state_id})[{segment_id}]",
                value=Fraction(outcome),
                variance=Fraction(0),
            )
        assert witness.latent_environment is not None
        law = witness.latent_environment.law_for(SolveSegment(segment_id))
        return ConditionalCorrectness(
            kind="bernoulli_latent_correctness",
            symbol=f"p_cond({witness.information_state.state_id})[{segment_id}]",
            value=law.success_prob,
            variance=law.success_prob * (1 - law.success_prob),
        )
