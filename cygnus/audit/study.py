"""Frozen-rollout estimator-study declarations and report rows (adapter-free)."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from cygnus.audit.estimator import (
    ArmStatistics,
    ConfidenceLaw,
    ConfidenceWeighting,
    EstimatorComparison,
    FrozenRolloutPolicy,
    PolicyGradientComparator,
    RolloutAtom,
    SegmentWeighting,
    UniformWeighting,
    WeightingRule,
)
from cygnus.audit.evaluation import RewardSpec
from cygnus.audit.model import AuditDeclarationError, JointWitness, SolveSegment


@dataclass(frozen=True)
class EstimatorStudySpec:
    """Researcher's explicit estimator-comparison declaration."""

    group_size: int
    policy: FrozenRolloutPolicy
    weightings: tuple[tuple[str, WeightingRule], ...]
    monte_carlo_replicates: int
    monte_carlo_seed: int

    def __post_init__(self) -> None:
        if self.group_size != self.policy.group_size:
            raise AuditDeclarationError(
                "estimator_study.group_size must match the frozen policy group size"
            )
        if self.monte_carlo_replicates < 0:
            raise AuditDeclarationError("estimator_study.monte_carlo_replicates must be nonnegative")


@dataclass(frozen=True)
class EstimatorStudyOutcome:
    """Comparison plus a single evidence-based estimator recommendation."""

    comparison: EstimatorComparison
    recommendation: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_gradient": str(self.comparison.target_gradient),
            "arms": [arm.as_dict() for arm in self.comparison.arms],
            "monte_carlo": [row.as_dict() for row in self.comparison.monte_carlo],
            "deterministic_verifier_calls": self.comparison.verifier_calls,
            "recommendation": self.recommendation,
        }


class EstimatorStudyRunner:
    """Use case: run every declared estimator arm and pick one recommendation."""

    def run(
        self,
        witness: JointWitness,
        reward: RewardSpec,
        spec: EstimatorStudySpec,
    ) -> EstimatorStudyOutcome:
        comparison = PolicyGradientComparator(spec.group_size).compare(
            spec.policy,
            witness,
            reward,
            weightings=spec.weightings,
            monte_carlo_replicates=spec.monte_carlo_replicates,
            monte_carlo_seed=spec.monte_carlo_seed,
        )
        return EstimatorStudyOutcome(
            comparison=comparison,
            recommendation=EstimatorRecommendation().recommend(comparison),
        )


class EstimatorRecommendation:
    """Chooses one estimator from observed bias, variance, and SNR — never variance alone."""

    def recommend(self, comparison: EstimatorComparison) -> dict[str, Any]:
        arms = list(comparison.arms)
        degenerate = self._degenerate(comparison)
        if degenerate is not None:
            return degenerate
        informative = [arm for arm in arms if not arm.is_zero_signal]
        if not informative:
            return {
                "preferred_arm": None,
                "verdict": "insufficient_signal",
                "rationale": (
                    "所有估计器臂的期望梯度均为零：冻结策略点上没有可优化的方向，"
                    "低方差或零方差不构成改进证据。"
                ),
            }
        best = max(informative, key=self._key)
        loo = comparison.arm("leave_one_out")
        rb_arm = next(
            (arm for arm in arms if arm.arm_id == "leave_one_out_exact_confidence"), None
        )
        notes = [
            f"首选 {best.arm_id}：|bias| = {abs(best.bias)}，"
            f"梯度方差 = {best.gradient_variance}，SNR² = {best.squared_signal_to_noise}。",
            "排序先看偏差与信号，再看方差；零期望梯度的臂被排除在首选之外。",
        ]
        if best.arm_id == "leave_one_out":
            notes.append(
                "LOO 在组内独立与 score 零均值条件下无偏，"
                "且此冻结样本上 SNR² 不低于其它臂。"
            )
        if rb_arm is not None and not rb_arm.is_zero_signal:
            share = rb_arm.conditional_variance_share
            notes.append(
                f"Rao–Blackwell 化（精确置信度期望）消除条件方差占比 {share}，"
                f"LOO+精确期望的 SNR² = {rb_arm.squared_signal_to_noise}；"
                "仅在置信度枚举成本可接受时值得实现。"
            )
        zero_signal = [arm.arm_id for arm in arms if arm.is_zero_signal]
        if zero_signal:
            notes.append(
                "零信号臂（不推荐，尽管方差可能更低）：" + ", ".join(zero_signal) + "。"
            )
        if loo.is_zero_signal and not best.is_zero_signal:
            notes.append("LOO 在此策略点零信号，首选落在其它臂，需复核目标定义。")
        return {
            "preferred_arm": best.arm_id,
            "verdict": "estimator_change_recommended" if best.arm_id != "self_inclusive" else "keep_default",
            "rationale": " ".join(notes),
        }

    @staticmethod
    def _degenerate(comparison: EstimatorComparison) -> dict[str, Any] | None:
        """A frozen group whose reward never varies carries no policy-gradient signal."""

        zero_variance = [
            arm for arm in comparison.arms if arm.gradient_variance == 0
        ]
        if not zero_variance:
            return None
        ids = ", ".join(arm.arm_id for arm in zero_variance)
        return {
            "preferred_arm": None,
            "verdict": "insufficient_signal",
            "rationale": (
                f"以下臂的组内奖励恒定、梯度方差为零：{ids}。"
                "冻结组没有可学习的差异，任何非零期望梯度都只是确定性的优势平移，"
                "不是训练信号；零方差或低方差在此不构成改进证据。"
            ),
        }

    @staticmethod
    def _key(arm: ArmStatistics) -> tuple[int, Fraction, Fraction]:
        snr = arm.squared_signal_to_noise
        return (
            1 if arm.bias == 0 else 0,
            snr if snr is not None else Fraction(0),
            -arm.gradient_variance,
        )


class EstimatorStudySpecBuilder:
    """Builds a study spec from already-parsed declaration values."""

    def build(
        self,
        group_size: int,
        atoms: tuple[RolloutAtom, ...],
        weightings: tuple[tuple[str, WeightingRule], ...],
        monte_carlo_replicates: int,
        monte_carlo_seed: int,
    ) -> EstimatorStudySpec:
        return EstimatorStudySpec(
            group_size=group_size,
            policy=FrozenRolloutPolicy(group_size=group_size, atoms=atoms),
            weightings=weightings,
            monte_carlo_replicates=monte_carlo_replicates,
            monte_carlo_seed=monte_carlo_seed,
        )


class WeightingRuleFactory:
    """Creates declared baseline weighting rules by name."""

    def create(self, kind: str, weights: dict[str, Fraction] | None) -> WeightingRule:
        if kind == "uniform":
            return UniformWeighting()
        if kind == "segment":
            if not weights:
                raise AuditDeclarationError(
                    "segment weighting requires explicit per-segment weights"
                )
            return SegmentWeighting(weights)
        if kind == "confidence":
            return ConfidenceWeighting()
        raise AuditDeclarationError(f"unknown weighting kind: {kind!r}")


class RolloutAtomFactory:
    """Creates frozen rollout atoms with an explicit confidence law."""

    def create(
        self,
        segment_id: str,
        score: Fraction,
        weight: Fraction,
        confidence: tuple[tuple[Fraction, Fraction], ...],
    ) -> RolloutAtom:
        return RolloutAtom(
            segment=SolveSegment(segment_id),
            log_prob_score=score,
            weight=weight,
            confidence=ConfidenceLaw(confidence),
        )
