"""Audit use case: validate declarations, evaluate exact risks, and check claims."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

from cygnus.audit.evaluation import AuditSummary, JointExpectationEvaluator, RewardSpec
from cygnus.audit.model import AuditDeclarationError, JointWitness


class PropositionKind(Enum):
    """The closed set of proposition kinds the T1 auditor can check."""

    CONDITIONAL_BRIER_OPTIMAL = "conditional_brier_optimal"
    MARGINAL_CALIBRATION_IMPLIES_CONDITIONAL = (
        "marginal_calibration_implies_conditional"
    )


@dataclass(frozen=True)
class PropositionClaim:
    """A falsifiable claim declared by the researcher."""

    claim_id: str
    kind: PropositionKind
    information_state: str | None
    expected: Fraction | None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, PropositionKind):
            raise AuditDeclarationError(
                f"claim kind must be a PropositionKind value, got {self.kind!r}"
            )
        if not self.information_state:
            raise AuditDeclarationError(
                f"claim {self.claim_id!r} must name an explicit information_state"
            )
        if self.expected is None:
            raise AuditDeclarationError(
                f"claim {self.claim_id!r} must declare an expected rational value"
            )


@dataclass(frozen=True)
class ClaimResult:
    claim_id: str
    kind: PropositionKind
    status: str
    detail: str
    counterexample: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": self.claim_id,
            "kind": self.kind.value,
            "status": self.status,
            "detail": self.detail,
        }
        if self.counterexample is not None:
            row["counterexample"] = self.counterexample
        return row


@dataclass(frozen=True)
class AuditOutcome:
    """Result of auditing one frozen witness."""

    witness: JointWitness
    reward: RewardSpec
    summary: AuditSummary
    claim_results: tuple[ClaimResult, ...]

    @property
    def has_refutation(self) -> bool:
        return any(item.status == "refuted" for item in self.claim_results)


class InformationStateAuditor:
    """Runs exact enumeration and proposition checks without Monte Carlo."""

    def __init__(self, evaluator: JointExpectationEvaluator) -> None:
        self.evaluator = evaluator

    def audit(
        self,
        witness: JointWitness,
        reward: RewardSpec,
        claims: tuple[PropositionClaim, ...],
    ) -> AuditOutcome:
        summary = self.evaluator.evaluate(witness, reward)
        results = tuple(self._check(witness, summary, claim) for claim in claims)
        return AuditOutcome(
            witness=witness,
            reward=reward,
            summary=summary,
            claim_results=results,
        )

    @staticmethod
    def _check(
        witness: JointWitness, summary: AuditSummary, claim: PropositionClaim
    ) -> ClaimResult:
        assert claim.information_state is not None
        assert claim.expected is not None
        if claim.information_state != witness.information_state.state_id:
            raise AuditDeclarationError(
                f"incompatible information_state on claim {claim.claim_id!r}: "
                f"declared {claim.information_state!r}, witness uses "
                f"{witness.information_state.state_id!r}"
            )
        if claim.kind is PropositionKind.CONDITIONAL_BRIER_OPTIMAL:
            matches = (
                summary.expected_brier_risk == summary.minimum_expected_brier_risk
                and summary.expected_brier_risk == claim.expected
            )
            if matches:
                return ClaimResult(
                    claim_id=claim.claim_id,
                    kind=claim.kind,
                    status="verified",
                    detail=(
                        "每一片条件 Brier 风险均等于该信息状态下的最小风险 "
                        f"{summary.minimum_expected_brier_risk}，总风险 "
                        f"{summary.expected_brier_risk} 达到下界。"
                    ),
                )
            return ClaimResult(
                claim_id=claim.claim_id,
                kind=claim.kind,
                status="refuted",
                detail=(
                    f"期望条件 Brier 风险 {summary.expected_brier_risk} 大于最小风险 "
                    f"{summary.minimum_expected_brier_risk}，置信度并非处处报出条件正确率。"
                ),
            )
        if claim.kind is PropositionKind.MARGINAL_CALIBRATION_IMPLIES_CONDITIONAL:
            mismatched = tuple(
                item
                for item in summary.slices
                if item.confidence != item.correctness.value
            )
            if not mismatched and summary.expected_confidence == summary.marginal_correctness_rate:
                return ClaimResult(
                    claim_id=claim.claim_id,
                    kind=claim.kind,
                    status="verified",
                    detail="所有切片的可测置信度均等于各自条件正确率。",
                )
            counterexample = {
                item.segment_id: {
                    "atom_weight": str(item.atom_weight),
                    "confidence": str(item.confidence),
                    "conditional_rate_kind": item.correctness.kind,
                    "conditional_rate": str(item.correctness.value),
                    "conditional_brier_risk": str(item.conditional_brier_risk),
                    "excess_brier_risk": str(
                        item.conditional_brier_risk - item.minimum_brier_risk
                    ),
                }
                for item in mismatched
            }
            return ClaimResult(
                claim_id=claim.claim_id,
                kind=claim.kind,
                status="refuted",
                detail=(
                    "边际校准或常数置信度不蕴含条件校准：存在信息状态切片，"
                    "其 𝓕-可测置信度偏离该状态下的条件正确率，"
                    "产生严格正的超额条件 Brier 风险。"
                ),
                counterexample=counterexample,
            )
        raise AuditDeclarationError(f"unsupported claim kind: {claim.kind!r}")
