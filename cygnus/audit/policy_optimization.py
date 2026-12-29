"""Exact finite-policy optimization for the T5 research prototype (spec #125).

This module belongs to the research core.  It models a finite joint action space
``(solve_segment, confidence_channel)`` with exact rational policy weights,
enumerates every frozen group of ``K`` rollouts exactly on the reference path,
and compares reward / baseline / confidence-expectation arms over the same
initialisation and budget.  Monte Carlo trajectories are a separate, clearly
labelled path that shares one seed, one sampling budget, and the same
per-position uniform stream order across arms; action trajectories may diverge
once policy updates differ.  No command-line, JSON, or production reward code
appears here.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

from microscopium import Condition, Lean, Relation, check

from cygnus.audit.estimator import (
    BaselineKind,
    ConfidenceLaw,
    ConfidenceMode,
    OutcomeSampler,
)
from cygnus.audit.exact import exact_rational
from cygnus.audit.model import (
    AuditDeclarationError,
    EnvironmentKind,
    JointWitness,
    SolveSegment,
)
from cygnus.audit.reward_comparison import BrierReward


class OptimizationRewardKind(Enum):
    """Reward shapes that admit exact rational iteration."""

    PAPER_CODE = "paper_code"
    PAPER_EQ8 = "paper_eq8"
    BRIER_EXTRA = "brier_extra"


@dataclass(frozen=True)
class OptimizationReward:
    """Exact rational reward shape used by one optimization arm."""

    kind: OptimizationRewardKind
    extra_weight: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        if self.extra_weight < 0:
            raise AuditDeclarationError("extra_weight must be nonnegative")
        if self.kind is not OptimizationRewardKind.BRIER_EXTRA and self.extra_weight != 0:
            raise AuditDeclarationError("extra_weight is only valid for brier_extra")

    @property
    def reward_id(self) -> str:
        if self.kind is OptimizationRewardKind.BRIER_EXTRA:
            return f"brier_extra_{self.extra_weight}"
        return self.kind.value

    @property
    def formula(self) -> str:
        if self.kind is OptimizationRewardKind.PAPER_CODE:
            return "1/2 + c/2 + (1/2)*(1 - (q - c)^2)"
        if self.kind is OptimizationRewardKind.PAPER_EQ8:
            return "c - (q - c)^2"
        return f"1 + c/2 - ((1 + {self.extra_weight})/2)*(q - c)^2"

    def evaluate(self, outcome: int, confidence: Fraction) -> Fraction:
        if outcome not in (0, 1):
            raise AuditDeclarationError("outcome must be 0 or 1")
        if not 0 <= confidence <= 1:
            raise AuditDeclarationError("confidence must lie in [0,1]")
        weight = (
            self.extra_weight
            if self.kind is OptimizationRewardKind.BRIER_EXTRA
            else Fraction(0)
        )
        brier = BrierReward(self.reward_id, weight).reward(outcome, confidence)
        if self.kind is OptimizationRewardKind.PAPER_EQ8:
            return 2 * (brier - 1)
        return brier

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.reward_id,
            "kind": self.kind.value,
            "extra_weight": (
                str(self.extra_weight)
                if self.kind is OptimizationRewardKind.BRIER_EXTRA
                else None
            ),
            "formula": self.formula,
        }


@dataclass(frozen=True)
class PolicyAction:
    """One joint action: a solve segment and its confidence channel."""

    action_id: str
    segment: SolveSegment
    confidence_law: ConfidenceLaw

    def __post_init__(self) -> None:
        if not self.action_id:
            raise AuditDeclarationError("policy action_id must be non-empty")


@dataclass(frozen=True)
class PolicyActionSpace:
    """The shared finite action space across every arm of one study."""

    actions: tuple[PolicyAction, ...]

    def __post_init__(self) -> None:
        if not self.actions:
            raise AuditDeclarationError("policy action space must be non-empty")
        ids = [action.action_id for action in self.actions]
        if len(set(ids)) != len(ids):
            raise AuditDeclarationError("policy action ids must be unique")

    @property
    def action_ids(self) -> tuple[str, ...]:
        return tuple(action.action_id for action in self.actions)

    def index(self, action_id: str) -> int:
        for position, action in enumerate(self.actions):
            if action.action_id == action_id:
                return position
        raise AuditDeclarationError(f"unknown policy action {action_id!r}")

    def segments(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(action.segment.segment_id for action in self.actions))


@dataclass(frozen=True)
class PolicyDistribution:
    """Exact rational policy weights aligned with one action space."""

    space: PolicyActionSpace
    values: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.space.actions):
            raise AuditDeclarationError("policy weights must match the action space")
        if any(weight < 0 for weight in self.values):
            raise AuditDeclarationError("policy weights must be nonnegative")
        if sum(self.values, Fraction(0)) != 1:
            raise AuditDeclarationError("policy weights must sum to 1")

    @property
    def weights_by_action(self) -> dict[str, Fraction]:
        return {
            action.action_id: weight
            for action, weight in zip(self.space.actions, self.values)
        }

    def weight_of(self, action_id: str) -> Fraction:
        return self.values[self.space.index(action_id)]

    def mass_on(self, action_ids: tuple[str, ...]) -> Fraction:
        wanted = set(action_ids)
        return sum(
            (weight for action, weight in zip(self.space.actions, self.values)
             if action.action_id in wanted),
            Fraction(0),
        )

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.PolicyOptimization",
            theorem="Frontier.policy_update_sum_one",
        ),
        relation=Relation(
            id="training.policy_optimization.updated.policy_update_sum_one",
            property="Normalize clipped action masses to sum to one.",
            conditions=(Condition("domain", "Nonnegative policy, positive normalizer and step, gradients equal exact target."),),
            mapping={
                "π": "self.values",
                "r": "expected rewards defining gradients",
                "η": "step_size",
                "policyTarget": "gradients by action id",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_target_and_projected_step",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.PolicyOptimization",
            theorem="Frontier.policy_update_nonnegative",
        ),
        relation=Relation(
            id="training.policy_optimization.updated.policy_update_nonnegative",
            property="Clipping preserves nonnegative weights.",
            conditions=(Condition("domain", "Nonnegative policy, positive normalizer and step, gradients equal exact target."),),
            mapping={
                "π": "self.values",
                "r": "expected rewards defining gradients",
                "η": "step_size",
                "policyTarget": "gradients by action id",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_target_and_projected_step",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.PolicyOptimization",
            theorem="Frontier.policy_update_objective_gain",
        ),
        relation=Relation(
            id="training.policy_optimization.updated.policy_update_objective_gain",
            property="The new objective minus the old equals normalized weighted advantage.",
            conditions=(Condition("domain", "Nonnegative policy, positive normalizer and step, gradients equal exact target."),),
            mapping={
                "π": "self.values",
                "r": "expected rewards defining gradients",
                "η": "step_size",
                "policyTarget": "gradients by action id",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_target_and_projected_step",
            ),
        ),
    )
    def updated(
        self, gradients: dict[str, Fraction], step_size: Fraction
    ) -> tuple["PolicyDistribution", tuple[str, ...]]:
        """Projected linearised multiplicative-weights step on log-weights.

        The ideal log-weight step ``w_j * exp(eta * G_j)`` is replaced by its
        first-order rational surrogate ``w_j * max(0, 1 + eta * G_j)`` and
        renormalised.  Every quantity stays an exact rational; the rule is the
        declared iterative algorithm, not a hidden numerical approximation.
        """
        if step_size <= 0:
            raise AuditDeclarationError("step_size must be positive")
        raw: list[Fraction] = []
        clipped: list[str] = []
        for action, weight in zip(self.space.actions, self.values):
            gradient = gradients.get(action.action_id)
            if gradient is None:
                raise AuditDeclarationError(
                    f"missing gradient component for {action.action_id!r}"
                )
            factor = 1 + step_size * gradient
            if factor <= 0:
                if weight > 0:
                    clipped.append(action.action_id)
                factor = Fraction(0)
            raw.append(weight * factor)
        total = sum(raw, Fraction(0))
        if total <= 0:
            raise AuditDeclarationError("policy update degenerated to zero total weight")
        return (
            PolicyDistribution(self.space, tuple(value / total for value in raw)),
            tuple(clipped),
        )


@dataclass(frozen=True)
class OptimizationThresholds:
    """Explicit boundary thresholds used for degeneration flags."""

    low_confidence_max: Fraction = Fraction(1, 10)
    saturation_min: Fraction = Fraction(9, 10)

    def __post_init__(self) -> None:
        if not 0 <= self.low_confidence_max <= self.saturation_min <= 1:
            raise AuditDeclarationError(
                "thresholds must satisfy 0 <= low_confidence_max <= saturation_min <= 1"
            )

    def as_dict(self) -> dict[str, str]:
        return {
            "low_confidence_max": str(self.low_confidence_max),
            "saturation_min": str(self.saturation_min),
        }


@dataclass(frozen=True)
class MonteCarloBudget:
    """Shared Monte Carlo budget: one seed and uniform stream order across arms."""

    seed: int
    groups_per_step: int

    def __post_init__(self) -> None:
        if self.groups_per_step < 1:
            raise AuditDeclarationError("monte_carlo.groups_per_step must be positive")

    def as_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "groups_per_step": self.groups_per_step,
            "coupling": (
                "same seed and per-position uniform draw order across arms; "
                "not a guarantee of identical action trajectories after policy updates"
            ),
        }


@dataclass(frozen=True)
class PolicyOptimizationArmSpec:
    """One declared arm: reward shape, group baseline, and confidence mode."""

    arm_id: str
    reward: OptimizationReward
    baseline: BaselineKind
    confidence_mode: ConfidenceMode

    def __post_init__(self) -> None:
        if not self.arm_id:
            raise AuditDeclarationError("arm_id must be non-empty")

    @property
    def is_original_rlcr(self) -> bool:
        return (
            self.reward.kind is OptimizationRewardKind.PAPER_CODE
            and self.baseline is BaselineKind.SELF_INCLUSIVE
            and self.confidence_mode is ConfidenceMode.SAMPLED
        )


@dataclass(frozen=True)
class PolicyOptimizationSpec:
    """Full T5 declaration: shared space/initialisation, arms and budget."""

    study_id: str
    group_size: int
    steps: int
    step_size: Fraction
    initial: PolicyDistribution
    arms: tuple[PolicyOptimizationArmSpec, ...]
    thresholds: OptimizationThresholds = OptimizationThresholds()
    monte_carlo: MonteCarloBudget = MonteCarloBudget(20261216, 1)

    def __post_init__(self) -> None:
        if not self.study_id:
            raise AuditDeclarationError("study_id must be non-empty")
        if self.group_size < 2:
            raise AuditDeclarationError("group_size must be at least 2")
        if self.steps < 1:
            raise AuditDeclarationError("steps must be positive")
        if self.step_size <= 0:
            raise AuditDeclarationError("step_size must be positive")
        if not self.arms:
            raise AuditDeclarationError("at least one optimization arm is required")
        ids = [arm.arm_id for arm in self.arms]
        if len(set(ids)) != len(ids):
            raise AuditDeclarationError("arm ids must be unique")


@dataclass(frozen=True)
class SegmentCalibration:
    """Conditional calibration of one solve segment slice of a policy."""

    segment: str
    mass: Fraction
    conditional_correctness_rate: Fraction
    conditional_mean_confidence: Fraction
    conditional_calibration_gap: Fraction
    conditional_brier_risk: Fraction

    def as_dict(self) -> dict[str, str]:
        return {
            "segment": self.segment,
            "mass": str(self.mass),
            "conditional_correctness_rate": str(self.conditional_correctness_rate),
            "conditional_mean_confidence": str(self.conditional_mean_confidence),
            "conditional_calibration_gap": str(self.conditional_calibration_gap),
            "conditional_brier_risk": str(self.conditional_brier_risk),
        }


@dataclass(frozen=True)
class PolicyMetrics:
    """Exact expected objective, calibration and confidence distribution."""

    expected_objective: Fraction
    expected_accuracy: Fraction
    expected_confidence: Fraction
    expected_brier_risk: Fraction
    confidence_distribution: tuple[tuple[Fraction, Fraction], ...]
    conditional: tuple[SegmentCalibration, ...]
    weighted_conditional_calibration_gap: Fraction
    max_conditional_calibration_gap: Fraction
    marginal_calibration_gap: Fraction

    def as_dict(self) -> dict[str, object]:
        return {
            "expected_objective": str(self.expected_objective),
            "expected_accuracy": str(self.expected_accuracy),
            "expected_confidence": str(self.expected_confidence),
            "confidence_distribution": {
                str(confidence): str(weight)
                for confidence, weight in self.confidence_distribution
            },
            "expected_brier_risk": str(self.expected_brier_risk),
            "conditional_calibration": {
                "by_segment": [item.as_dict() for item in self.conditional],
                "weighted_gap": str(self.weighted_conditional_calibration_gap),
                "max_gap": str(self.max_conditional_calibration_gap),
            },
            "marginal_calibration_gap": str(self.marginal_calibration_gap),
        }


@dataclass(frozen=True)
class ActionStatistics:
    """Exact per-action statistics under the environment and confidence law."""

    action_id: str
    segment: str
    expected_reward: Fraction
    accuracy: Fraction
    expected_confidence: Fraction
    expected_brier_risk: Fraction


class ActionStatisticsBuilder:
    """Computes exact per-action expectations from the declared witness."""

    def __init__(self, sampler: OutcomeSampler) -> None:
        self.sampler = sampler

    @check(
        Lean(project="cygnus", module="Frontier.Bridge.RewardIdentity", theorem="Frontier.est_reward_expectation_bridge"),
        relation=Relation(
            id="confidence.action",
            property="Paper expectation from accuracy and Brier risk.",
            conditions=(Condition("domain", "Finite product law per action, unmodified paper reward"),),
            mapping={"P": "outcome_weight times confidence_weight", "C": "outcome", "Q": "confidence"},
            tests=(
                "tests/audit/test_policy_optimization_cli.py::TestPolicyOptimizationCli::test_cli_exact_trace_static_vs_iterative_and_common_random_numbers",
            ),
        ),
    )
    def build(
        self, space: PolicyActionSpace, reward: OptimizationReward
    ) -> tuple[ActionStatistics, ...]:
        rows: list[ActionStatistics] = []
        for action in space.actions:
            outcome_law = self.sampler.law(action.segment)
            accuracy = sum(
                (outcome * weight for outcome, weight in outcome_law), Fraction(0)
            )
            mean_confidence = sum(
                (confidence * weight
                 for confidence, weight in action.confidence_law.support),
                Fraction(0),
            )
            brier = Fraction(0)
            mean_reward = Fraction(0)
            for outcome, outcome_weight in outcome_law:
                for confidence, confidence_weight in action.confidence_law.support:
                    joint = outcome_weight * confidence_weight
                    brier += joint * (confidence - outcome) ** 2
                    mean_reward += joint * reward.evaluate(outcome, confidence)
            rows.append(
                ActionStatistics(
                    action_id=action.action_id,
                    segment=action.segment.segment_id,
                    expected_reward=mean_reward,
                    accuracy=accuracy,
                    expected_confidence=mean_confidence,
                    expected_brier_risk=brier,
                )
            )
        return tuple(rows)


class PolicyMetricsEvaluator:
    """Evaluates exact policy metrics from precomputed action statistics."""

    def evaluate(
        self,
        distribution: PolicyDistribution,
        statistics: tuple[ActionStatistics, ...],
        reward_id: str,
    ) -> PolicyMetrics:
        if len(statistics) != len(distribution.space.actions):
            raise AuditDeclarationError("statistics do not match the action space")
        objective = sum(
            (weight * item.expected_reward
             for weight, item in zip(distribution.values, statistics)),
            Fraction(0),
        )
        accuracy = sum(
            (weight * item.accuracy
             for weight, item in zip(distribution.values, statistics)),
            Fraction(0),
        )
        mean_confidence = sum(
            (weight * item.expected_confidence
             for weight, item in zip(distribution.values, statistics)),
            Fraction(0),
        )
        brier = sum(
            (weight * item.expected_brier_risk
             for weight, item in zip(distribution.values, statistics)),
            Fraction(0),
        )
        confidence_mass: dict[Fraction, Fraction] = {}
        for action, weight in zip(distribution.space.actions, distribution.values):
            if weight == 0:
                continue
            for confidence, channel_weight in action.confidence_law.support:
                confidence_mass[confidence] = (
                    confidence_mass.get(confidence, Fraction(0))
                    + weight * channel_weight
                )
        distribution_rows = tuple(sorted(confidence_mass.items()))

        conditional_rows: list[SegmentCalibration] = []
        weighted_gap = Fraction(0)
        max_gap = Fraction(0)
        for segment in distribution.space.segments():
            members = [
                (weight, item)
                for action, weight, item in zip(
                    distribution.space.actions, distribution.values, statistics
                )
                if action.segment.segment_id == segment
            ]
            mass = sum((weight for weight, _ in members), Fraction(0))
            if mass == 0:
                continue
            cond_rate = sum((weight * item.accuracy for weight, item in members), Fraction(0)) / mass
            cond_conf = sum(
                (weight * item.expected_confidence for weight, item in members), Fraction(0)
            ) / mass
            cond_brier = sum(
                (weight * item.expected_brier_risk for weight, item in members), Fraction(0)
            ) / mass
            gap = abs(cond_conf - cond_rate)
            conditional_rows.append(
                SegmentCalibration(
                    segment=segment,
                    mass=mass,
                    conditional_correctness_rate=cond_rate,
                    conditional_mean_confidence=cond_conf,
                    conditional_calibration_gap=gap,
                    conditional_brier_risk=cond_brier,
                )
            )
            weighted_gap += mass * gap
            if gap > max_gap:
                max_gap = gap
        return PolicyMetrics(
            expected_objective=objective,
            expected_accuracy=accuracy,
            expected_confidence=mean_confidence,
            expected_brier_risk=brier,
            confidence_distribution=distribution_rows,
            conditional=tuple(conditional_rows),
            weighted_conditional_calibration_gap=weighted_gap,
            max_conditional_calibration_gap=max_gap,
            marginal_calibration_gap=abs(mean_confidence - accuracy),
        )


class StaticOptimumEvaluator:
    """Exact static (vertex) optimum of the finite linear policy objective."""

    def evaluate(
        self,
        space: PolicyActionSpace,
        statistics: tuple[ActionStatistics, ...],
        reward: OptimizationReward,
        metrics_evaluator: PolicyMetricsEvaluator,
    ) -> dict[str, Any]:
        best_reward = max(item.expected_reward for item in statistics)
        reward_optimal = [
            item for item in statistics if item.expected_reward == best_reward
        ]
        reward_optimal.sort(key=lambda item: item.action_id)
        chosen = reward_optimal[0]
        best_accuracy = max(item.accuracy for item in statistics)
        accuracy_optimal = sorted(
            item.action_id for item in statistics if item.accuracy == best_accuracy
        )
        chosen_index = space.index(chosen.action_id)
        vertex_values = tuple(
            Fraction(1) if index == chosen_index else Fraction(0)
            for index in range(len(space.actions))
        )
        vertex = PolicyDistribution(space, vertex_values)
        metrics = metrics_evaluator.evaluate(vertex, statistics, reward.reward_id)
        return {
            "reward": reward.as_dict(),
            "max_expected_reward": str(best_reward),
            "reward_optimal_actions": [
                {
                    "action_id": item.action_id,
                    "segment": item.segment,
                    "expected_reward": str(item.expected_reward),
                    "accuracy": str(item.accuracy),
                    "expected_confidence": str(item.expected_confidence),
                }
                for item in reward_optimal
            ],
            "chosen_action": chosen.action_id,
            "accuracy_optimal_max": str(best_accuracy),
            "accuracy_optimal_actions": accuracy_optimal,
            "metrics": metrics.as_dict(),
            "actions": [
                {
                    "action_id": item.action_id,
                    "segment": item.segment,
                    "expected_reward": str(item.expected_reward),
                    "accuracy": str(item.accuracy),
                    "expected_confidence": str(item.expected_confidence),
                    "expected_brier_risk": str(item.expected_brier_risk),
                }
                for item in statistics
            ],
        }


@dataclass(frozen=True)
class RolloutLeaf:
    action_index: int
    action_id: str
    outcome: int
    confidence: Fraction | None
    reward: Fraction
    weight: Fraction


class FrozenGroupEnumerator:
    """Enumerates every frozen group of K rollouts exactly."""

    def __init__(self, sampler: OutcomeSampler) -> None:
        self.sampler = sampler

    def leaves(
        self,
        distribution: PolicyDistribution,
        reward: OptimizationReward,
        mode: ConfidenceMode,
    ) -> tuple[RolloutLeaf, ...]:
        rows: list[RolloutLeaf] = []
        for index, (action, weight) in enumerate(
            zip(distribution.space.actions, distribution.values)
        ):
            if weight == 0:
                continue
            outcome_law = self.sampler.law(action.segment)
            for outcome, outcome_weight in outcome_law:
                if mode is ConfidenceMode.SAMPLED:
                    for confidence, confidence_weight in action.confidence_law.support:
                        rows.append(
                            RolloutLeaf(
                                action_index=index,
                                action_id=action.action_id,
                                outcome=outcome,
                                confidence=confidence,
                                reward=reward.evaluate(outcome, confidence),
                                weight=weight * outcome_weight * confidence_weight,
                            )
                        )
                else:
                    expected_reward = sum(
                        (
                            confidence_weight * reward.evaluate(outcome, confidence)
                            for confidence, confidence_weight in action.confidence_law.support
                        ),
                        Fraction(0),
                    )
                    rows.append(
                        RolloutLeaf(
                            action_index=index,
                            action_id=action.action_id,
                            outcome=outcome,
                            confidence=None,
                            reward=expected_reward,
                            weight=weight * outcome_weight,
                        )
                    )
        return tuple(rows)

    @staticmethod
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_loo_unbiased",
        ),
        relation=Relation(
            id="training.policy_optimization.group_gradient.audit_loo_unbiased",
            property="LEAVE_ONE_OUT recovers the action target.",
            conditions=(Condition("domain", "K > 1 iid policy draws, equal diagonal moments, zero off-diagonal moments."),),
            mapping={
                "d": "product law from distribution",
                "K": "length of action_indices",
                "X": "rewards",
                "D": "action indicator minus policy mass",
                "g": "action target component",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_exact_group_expectations",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_self_inclusive_scaling",
        ),
        relation=Relation(
            id="training.policy_optimization.group_gradient.audit_self_inclusive_scaling",
            property="SELF_INCLUSIVE scales the target by (K-1)/K.",
            conditions=(Condition("domain", "K > 1 iid policy draws, equal diagonal moments, zero off-diagonal moments."),),
            mapping={
                "d": "product law from distribution",
                "K": "length of action_indices",
                "X": "rewards",
                "D": "action indicator minus policy mass",
                "g": "action target component",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_exact_group_expectations",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_scale_compensated_bias",
        ),
        relation=Relation(
            id="training.policy_optimization.group_gradient.audit_scale_compensated_bias",
            property="SCALE_COMPENSATED scales the target by (K-2)/(K-1).",
            conditions=(Condition("domain", "K > 1 iid policy draws, equal diagonal moments, zero off-diagonal moments."),),
            mapping={
                "d": "product law from distribution",
                "K": "length of action_indices",
                "X": "rewards",
                "D": "action indicator minus policy mass",
                "g": "action target component",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_exact_group_expectations",
            ),
        ),
    )
    def group_gradient(
        distribution: PolicyDistribution,
        action_indices: tuple[int, ...],
        rewards: tuple[Fraction, ...],
        baseline: BaselineKind,
    ) -> tuple[Fraction, ...]:
        size = len(action_indices)
        total = sum(rewards, Fraction(0))
        if baseline is BaselineKind.SELF_INCLUSIVE:
            baselines = (total / size,) * size
        elif baseline is BaselineKind.SCALE_COMPENSATED:
            baselines = (total / (size - 1),) * size
        elif baseline is BaselineKind.LEAVE_ONE_OUT:
            baselines = tuple((total - value) / (size - 1) for value in rewards)
        else:
            raise AuditDeclarationError(f"unsupported baseline {baseline!r}")
        coefficients = tuple(
            reward - base for reward, base in zip(rewards, baselines)
        )
        sum_coefficients = sum(coefficients, Fraction(0))
        gradient = [
            -weight * sum_coefficients / size for weight in distribution.values
        ]
        for index, coefficient in zip(action_indices, coefficients):
            gradient[index] += coefficient / size
        return tuple(gradient)

    def statistics(
        self,
        distribution: PolicyDistribution,
        reward: OptimizationReward,
        baseline: BaselineKind,
        mode: ConfidenceMode,
        group_size: int,
        action_statistics: tuple[ActionStatistics, ...],
    ) -> dict[str, Any]:
        leaves = self.leaves(distribution, reward, mode)
        if not leaves:
            raise AuditDeclarationError("policy has no positive-weight rollout leaves")
        action_count = len(distribution.space.actions)
        expected = [Fraction(0)] * action_count
        second = [Fraction(0)] * action_count
        all_equal_reward = Fraction(0)
        any_equal_reward = Fraction(0)
        all_equal_confidence = Fraction(0)
        any_equal_confidence = Fraction(0)
        confidence_ties_defined = all(
            leaf.confidence is not None for leaf in leaves
        )
        groups_evaluated = 0
        for group in itertools.product(leaves, repeat=group_size):
            weight = Fraction(1)
            for leaf in group:
                weight *= leaf.weight
            if weight == 0:
                continue
            groups_evaluated += 1
            action_indices = tuple(leaf.action_index for leaf in group)
            rewards = tuple(leaf.reward for leaf in group)
            gradient = self.group_gradient(
                distribution, action_indices, rewards, baseline
            )
            for index, value in enumerate(gradient):
                expected[index] += weight * value
                second[index] += weight * value * value
            distinct_rewards = len(set(rewards))
            if distinct_rewards == 1:
                all_equal_reward += weight
            if distinct_rewards < group_size:
                any_equal_reward += weight
            if confidence_ties_defined:
                confidences = tuple(leaf.confidence for leaf in group)
                distinct_confidences = len(set(confidences))
                if distinct_confidences == 1:
                    all_equal_confidence += weight
                if distinct_confidences < group_size:
                    any_equal_confidence += weight
        expected_dict = {
            action.action_id: value
            for action, value in zip(distribution.space.actions, expected)
        }
        target = self.policy_gradient_target(
            distribution, action_statistics
        )
        bias_dict = {
            action_id: expected_dict[action_id] - target[action_id]
            for action_id in distribution.space.action_ids
        }
        bias_l2_squared = sum(
            (value * value for value in bias_dict.values()), Fraction(0)
        )
        second_trace = sum(second, Fraction(0))
        variance_trace = sum(
            (moment - mean * mean for moment, mean in zip(second, expected)),
            Fraction(0),
        )
        squared_signal = sum((value * value for value in expected), Fraction(0))
        squared_signal_to_noise = (
            squared_signal / variance_trace if variance_trace > 0 else None
        )
        return {
            "target": target,
            "expected": expected_dict,
            "bias": bias_dict,
            "bias_l2_squared": bias_l2_squared,
            "second_moment_trace": second_trace,
            "variance_trace": variance_trace,
            "squared_signal_to_noise": squared_signal_to_noise,
            "zero_signal": all(value == 0 for value in expected),
            "enumerated_groups": groups_evaluated,
            "rollout_leaves": len(leaves),
            "group_ties": {
                "all_equal_reward_probability": str(all_equal_reward),
                "any_equal_reward_probability": str(any_equal_reward),
                "all_equal_confidence_probability": (
                    str(all_equal_confidence) if confidence_ties_defined else None
                ),
                "any_equal_confidence_probability": (
                    str(any_equal_confidence) if confidence_ties_defined else None
                ),
            },
            "raw": {
                "expected_by_index": tuple(expected),
                "second_by_index": tuple(second),
            },
        }

    @staticmethod
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.PolicyOptimization",
            theorem="Frontier.policy_sum_target_eq_zero",
        ),
        relation=Relation(
            id="training.policy_optimization.policy_gradient_target.policy_sum_target_eq_zero",
            property="Expected action-score components sum to zero.",
            conditions=(Condition("domain", "Normalized policy, statistics aligned by action."),),
            mapping={
                "π": "distribution.values",
                "r": "statistics expected rewards",
            },
            tests=(
                "tests/audit/test_policy_identities.py::TestPolicyIdentities::test_target_and_projected_step",
            ),
        ),
    )
    def policy_gradient_target(
        distribution: PolicyDistribution,
        statistics: tuple[ActionStatistics, ...],
    ) -> dict[str, Fraction]:
        """Baseline-free target ``E[sum_i R_i s_i / K]`` per component."""

        objective = sum(
            (weight * item.expected_reward
             for weight, item in zip(distribution.values, statistics)),
            Fraction(0),
        )
        return {
            action.action_id: weight * (item.expected_reward - objective)
            for action, weight, item in zip(
                distribution.space.actions, distribution.values, statistics
            )
        }

    @classmethod
    def expected_gradient(
        cls,
        distribution: PolicyDistribution,
        statistics: tuple[ActionStatistics, ...],
        baseline: BaselineKind,
        group_size: int,
    ) -> dict[str, Fraction]:
        """Exact expectation of the group estimator under each baseline."""

        target = cls.policy_gradient_target(distribution, statistics)
        if baseline is BaselineKind.SELF_INCLUSIVE:
            factor = Fraction(group_size - 1, group_size)
        elif baseline is BaselineKind.SCALE_COMPENSATED:
            factor = Fraction(group_size - 2, group_size - 1)
        else:
            factor = Fraction(1)
        return {
            action_id: factor * value for action_id, value in target.items()
        }


_DEGENERATION_KINDS = (
    "low_confidence_degenerate",
    "confidence_saturated",
    "accuracy_dropped",
    "accuracy_below_initial",
    "within_group_all_equal_reward",
    "within_group_any_equal_reward",
    "within_group_confidence_tie",
)

_TRACE_FLAG_KINDS = _DEGENERATION_KINDS + ("zero_expected_gradient",)


class UniformStreamSampler:
    """Draws exact rational uniforms and maps them to declared discrete laws."""

    def uniform(self, rng: random.Random) -> Fraction:
        return Fraction(rng.random()).limit_denominator(10**9)

    def categorical_index(self, weights: tuple[Fraction, ...], uniform: Fraction) -> int:
        cumulative = Fraction(0)
        last_positive = 0
        for index, weight in enumerate(weights):
            if weight <= 0:
                continue
            last_positive = index
            cumulative += weight
            if uniform < cumulative:
                return index
        return last_positive

    def from_discrete(
        self, support: tuple[tuple[Any, Fraction], ...], uniform: Fraction
    ) -> Any:
        cumulative = Fraction(0)
        for value, weight in support:
            cumulative += weight
            if uniform < cumulative:
                return value
        return support[-1][0]


class PolicyOptimizationRunner:
    """Runs every declared optimization arm over the exact and MC paths."""

    def __init__(self, spec: PolicyOptimizationSpec, witness: JointWitness) -> None:
        self.spec = spec
        self.witness = witness
        self.sampler = OutcomeSampler(witness)
        self.statistics_builder = ActionStatisticsBuilder(self.sampler)
        self.metrics_evaluator = PolicyMetricsEvaluator()
        self.static_evaluator = StaticOptimumEvaluator()
        self.enumerator = FrozenGroupEnumerator(self.sampler)
        self.stream_sampler = UniformStreamSampler()
        self._statistics_cache: dict[str, tuple[ActionStatistics, ...]] = {}

    def run(self) -> dict[str, Any]:
        space = self.spec.initial.space
        arm_results: list[dict[str, Any]] = []
        for arm in self.spec.arms:
            statistics = self._statistics_for(arm.reward, space)
            static = self.static_evaluator.evaluate(
                space, statistics, arm.reward, self.metrics_evaluator
            )
            exact_trace = self._exact_trace(arm, statistics, static)
            exact_analysis = self._analyse_trace(exact_trace, static)
            mc_trace = self._monte_carlo_trace(arm, statistics, static)
            mc_analysis = self._analyse_trace(mc_trace, static)
            arm_results.append(
                {
                    "arm": self._arm_dict(arm),
                    "static_optimum": static,
                    "exact_reference": {
                        "path": "exact_reference",
                        "method": (
                            "enumerate every frozen K-rollout group over the exact "
                            "rational policy/outcome/confidence laws and update by the "
                            "exact expected gradient"
                        ),
                        "trace": exact_trace,
                        "analysis": exact_analysis,
                    },
                    "monte_carlo": {
                        "path": "monte_carlo",
                        "budget": self.spec.monte_carlo.as_dict(),
                        "method": (
                            "sample K-rollout groups with one fixed seed and identical "
                            "per-position uniform draw order across arms; action "
                            "trajectories may diverge after policy updates; policy "
                            "updates use the sampled group gradient"
                        ),
                        "trace": mc_trace,
                        "analysis": mc_analysis,
                    },
                }
            )
        report: dict[str, Any] = {
            "study": {
                "study_id": self.spec.study_id,
                "group_size": self.spec.group_size,
                "steps": self.spec.steps,
                "step_size": str(self.spec.step_size),
                "thresholds": self.spec.thresholds.as_dict(),
                "confidence_modes": {
                    ConfidenceMode.SAMPLED.value: "采样置信度",
                    ConfidenceMode.EXACT_EXPECTATION.value: "精确置信度期望（Rao–Blackwell）",
                },
                "baselines": {
                    baseline.value: baseline.label_zh for baseline in BaselineKind
                },
                "monte_carlo": self.spec.monte_carlo.as_dict(),
                "environment_kind": self.witness.kind.value,
            },
            "action_space": [
                {
                    "action_id": action.action_id,
                    "solve_segment": {
                        "segment_id": action.segment.segment_id,
                    },
                    "confidence_support": [
                        {"value": str(value), "weight": str(weight)}
                        for value, weight in action.confidence_law.support
                    ],
                }
                for action in space.actions
            ],
            "initial_policy": {
                action.action_id: str(weight)
                for action, weight in zip(space.actions, self.spec.initial.values)
            },
            "arms": arm_results,
            "static_vs_iterative": self._static_vs_iterative(arm_results),
            "verifier_calls": self.sampler.verifier_calls,
            "stochastic_outcome_draws": self.sampler.stochastic_outcome_draws,
        }
        report["recommendation"] = PolicyOptimizationRecommendation().build(arm_results)
        return report

    def _statistics_for(
        self, reward: OptimizationReward, space: PolicyActionSpace
    ) -> tuple[ActionStatistics, ...]:
        if reward.reward_id not in self._statistics_cache:
            self._statistics_cache[reward.reward_id] = self.statistics_builder.build(
                space, reward
            )
        return self._statistics_cache[reward.reward_id]

    @staticmethod
    def _arm_dict(arm: PolicyOptimizationArmSpec) -> dict[str, Any]:
        confidence_label = (
            "采样置信度"
            if arm.confidence_mode is ConfidenceMode.SAMPLED
            else "精确置信度期望（Rao–Blackwell）"
        )
        return {
            "arm_id": arm.arm_id,
            "reward": arm.reward.as_dict(),
            "baseline": arm.baseline.value,
            "baseline_label_zh": arm.baseline.label_zh,
            "confidence_mode": arm.confidence_mode.value,
            "confidence_mode_label_zh": confidence_label,
            "is_original_rlcr": arm.is_original_rlcr,
        }

    def _flags(
        self,
        metrics: PolicyMetrics,
        expected_gradient: dict[str, Fraction],
        previous_accuracy: Fraction | None,
        initial_accuracy: Fraction,
        within_group_all_equal_reward: bool,
        within_group_any_equal_reward: bool,
        within_group_confidence_tie: bool,
        zero_signal_override: bool | None = None,
    ) -> dict[str, bool]:
        zero_signal = (
            all(value == 0 for value in expected_gradient.values())
            if zero_signal_override is None
            else zero_signal_override
        )
        low_confidence = (
            metrics.expected_confidence <= self.spec.thresholds.low_confidence_max
        )
        return {
            "zero_expected_gradient": zero_signal,
            "low_confidence": low_confidence,
            "low_confidence_degenerate": (
                low_confidence and metrics.expected_accuracy <= Fraction(1, 2)
            ),
            "confidence_saturated": (
                metrics.expected_confidence >= self.spec.thresholds.saturation_min
            ),
            "accuracy_dropped": (
                previous_accuracy is not None
                and metrics.expected_accuracy < previous_accuracy
            ),
            "accuracy_below_initial": metrics.expected_accuracy < initial_accuracy,
            "within_group_all_equal_reward": within_group_all_equal_reward,
            "within_group_any_equal_reward": within_group_any_equal_reward,
            "within_group_confidence_tie": within_group_confidence_tie,
        }

    def _exact_trace(
        self,
        arm: PolicyOptimizationArmSpec,
        statistics: tuple[ActionStatistics, ...],
        static: dict[str, Any],
    ) -> list[dict[str, Any]]:
        distribution = self.spec.initial
        initial_metrics = self.metrics_evaluator.evaluate(
            distribution, statistics, arm.reward.reward_id
        )
        initial_accuracy = initial_metrics.expected_accuracy
        previous_accuracy: Fraction | None = None
        static_max = Fraction(static["max_expected_reward"])
        accuracy_max = Fraction(static["accuracy_optimal_max"])
        trace: list[dict[str, Any]] = []
        for step in range(self.spec.steps + 1):
            metrics = self.metrics_evaluator.evaluate(
                distribution, statistics, arm.reward.reward_id
            )
            gradient_stats = self.enumerator.statistics(
                distribution,
                arm.reward,
                arm.baseline,
                arm.confidence_mode,
                self.spec.group_size,
                statistics,
            )
            expected_gradient = gradient_stats["expected"]
            ties = gradient_stats["group_ties"]
            flags = self._flags(
                metrics,
                expected_gradient,
                previous_accuracy,
                initial_accuracy,
                Fraction(ties["all_equal_reward_probability"]) == 1,
                Fraction(ties["any_equal_reward_probability"]) == 1,
                (
                    ties["any_equal_confidence_probability"] is not None
                    and Fraction(ties["any_equal_confidence_probability"]) == 1
                ),
            )
            record: dict[str, Any] = {
                "step": step,
                "weights": {
                    action.action_id: str(weight)
                    for action, weight in zip(
                        distribution.space.actions, distribution.values
                    )
                },
                "active_actions": [
                    action.action_id
                    for action, weight in zip(
                        distribution.space.actions, distribution.values
                    )
                    if weight > 0
                ],
                "metrics": metrics.as_dict(),
                "gradient_target": {
                    action_id: str(value)
                    for action_id, value in gradient_stats["target"].items()
                },
                "gradient_expected": {
                    action_id: str(value)
                    for action_id, value in expected_gradient.items()
                },
                "gradient_bias": {
                    action_id: str(value)
                    for action_id, value in gradient_stats["bias"].items()
                },
                "gradient_bias_l2_squared": str(
                    gradient_stats["bias_l2_squared"]
                ),
                "gradient_second_moment_trace": str(
                    gradient_stats["second_moment_trace"]
                ),
                "gradient_variance_trace": str(gradient_stats["variance_trace"]),
                "gradient_squared_signal_to_noise": (
                    str(gradient_stats["squared_signal_to_noise"])
                    if gradient_stats["squared_signal_to_noise"] is not None
                    else None
                ),
                "enumerated_groups": gradient_stats["enumerated_groups"],
                "rollout_leaves": gradient_stats["rollout_leaves"],
                "group_ties": gradient_stats["group_ties"],
                "static_reward_gap": str(static_max - metrics.expected_objective),
                "static_accuracy_gap": str(accuracy_max - metrics.expected_accuracy),
                "flags": flags,
                "clipped_actions": [],
                "next_weights": None,
            }
            if arm.confidence_mode is ConfidenceMode.EXACT_EXPECTATION:
                sampled_stats = self.enumerator.statistics(
                    distribution,
                    arm.reward,
                    arm.baseline,
                    ConfidenceMode.SAMPLED,
                    self.spec.group_size,
                    statistics,
                )
                conditional_variance = (
                    sampled_stats["variance_trace"] - gradient_stats["variance_trace"]
                )
                sampled_variance = sampled_stats["variance_trace"]
                record["confidence_conditional_variance"] = {
                    "sampled_variance_trace": str(sampled_variance),
                    "exact_variance_trace": str(gradient_stats["variance_trace"]),
                    "conditional_variance_trace": str(conditional_variance),
                    "conditional_variance_share": (
                        str(conditional_variance / sampled_variance)
                        if sampled_variance > 0
                        else None
                    ),
                }
            if step < self.spec.steps:
                next_distribution, clipped = distribution.updated(
                    expected_gradient, self.spec.step_size
                )
                record["clipped_actions"] = list(clipped)
                record["next_weights"] = {
                    action.action_id: str(weight)
                    for action, weight in zip(
                        next_distribution.space.actions, next_distribution.values
                    )
                }
                distribution = next_distribution
            previous_accuracy = metrics.expected_accuracy
            trace.append(record)
        return trace

    def _monte_carlo_trace(
        self,
        arm: PolicyOptimizationArmSpec,
        statistics: tuple[ActionStatistics, ...],
        static: dict[str, Any],
    ) -> list[dict[str, Any]]:
        distribution = self.spec.initial
        rng = random.Random(self.spec.monte_carlo.seed)
        initial_metrics = self.metrics_evaluator.evaluate(
            distribution, statistics, arm.reward.reward_id
        )
        initial_accuracy = initial_metrics.expected_accuracy
        previous_accuracy: Fraction | None = None
        static_max = Fraction(static["max_expected_reward"])
        accuracy_max = Fraction(static["accuracy_optimal_max"])
        trace: list[dict[str, Any]] = []
        group_size = self.spec.group_size
        for step in range(self.spec.steps + 1):
            metrics = self.metrics_evaluator.evaluate(
                distribution, statistics, arm.reward.reward_id
            )
            closed_form = self.enumerator.expected_gradient(
                distribution, statistics, arm.baseline, group_size
            )
            sampled_gradient: dict[str, Fraction] | None = None
            group_records: list[dict[str, Any]] = []
            tie_counts = {
                "total_groups": 0,
                "all_equal_reward_groups": 0,
                "any_equal_reward_groups": 0,
                "confidence_tie_groups": 0,
            }
            if step < self.spec.steps:
                action_count = len(distribution.space.actions)
                gradient_sum = [Fraction(0)] * action_count
                for _ in range(self.spec.monte_carlo.groups_per_step):
                    action_indices: list[int] = []
                    rewards: list[Fraction] = []
                    outcomes: list[int] = []
                    confidences: list[Fraction] = []
                    reward_strings: list[str] = []
                    confidence_strings: list[str] = []
                    action_ids: list[str] = []
                    for _ in range(group_size):
                        # Fixed three-uniform order per rollout, consumed for every
                        # arm and every step.  Arms share seed and stream positions;
                        # after policies diverge the same uniform maps to different
                        # actions, so this is not paired action-level coupling.
                        action_uniform = self.stream_sampler.uniform(rng)
                        outcome_uniform = self.stream_sampler.uniform(rng)
                        confidence_uniform = self.stream_sampler.uniform(rng)
                        index = self.stream_sampler.categorical_index(
                            distribution.values, action_uniform
                        )
                        action = distribution.space.actions[index]
                        outcome_law = self.sampler.law(action.segment)
                        outcome = self.stream_sampler.from_discrete(
                            outcome_law, outcome_uniform
                        )
                        if len(outcome_law) > 1:
                            self.sampler.stochastic_outcome_draws += 1
                        confidence = self.stream_sampler.from_discrete(
                            action.confidence_law.support, confidence_uniform
                        )
                        if arm.confidence_mode is ConfidenceMode.SAMPLED:
                            reward_value = arm.reward.evaluate(outcome, confidence)
                        else:
                            reward_value = sum(
                                (
                                    confidence_weight
                                    * arm.reward.evaluate(outcome, value)
                                    for value, confidence_weight in action.confidence_law.support
                                ),
                                Fraction(0),
                            )
                        action_indices.append(index)
                        action_ids.append(action.action_id)
                        outcomes.append(outcome)
                        confidences.append(confidence)
                        confidence_strings.append(str(confidence))
                        rewards.append(reward_value)
                        reward_strings.append(str(reward_value))
                    group_gradient = FrozenGroupEnumerator.group_gradient(
                        distribution,
                        tuple(action_indices),
                        tuple(rewards),
                        arm.baseline,
                    )
                    for component, value in enumerate(group_gradient):
                        gradient_sum[component] += value
                    distinct_rewards = len(set(rewards))
                    distinct_confidences = len(set(confidences))
                    all_equal_reward = distinct_rewards == 1
                    any_equal_reward = distinct_rewards < group_size
                    confidence_tie = distinct_confidences < group_size
                    tie_counts["total_groups"] += 1
                    tie_counts["all_equal_reward_groups"] += int(all_equal_reward)
                    tie_counts["any_equal_reward_groups"] += int(any_equal_reward)
                    tie_counts["confidence_tie_groups"] += int(confidence_tie)
                    group_records.append(
                        {
                            "actions": action_ids,
                            "outcomes": outcomes,
                            "rewards": reward_strings,
                            "drawn_confidences": confidence_strings,
                            "all_equal_reward": all_equal_reward,
                            "any_equal_reward": any_equal_reward,
                            "confidence_tie": confidence_tie,
                        }
                    )
                sampled_gradient = {
                    action.action_id: gradient_sum[position]
                    / self.spec.monte_carlo.groups_per_step
                    for position, action in enumerate(distribution.space.actions)
                }
                next_distribution, clipped = distribution.updated(
                    sampled_gradient, self.spec.step_size
                )
                next_weights = {
                    action.action_id: str(weight)
                    for action, weight in zip(
                        next_distribution.space.actions, next_distribution.values
                    )
                }
                clipped_actions = list(clipped)
            else:
                next_distribution = distribution
                next_weights = None
                clipped_actions = []
            flags = self._flags(
                metrics,
                closed_form,
                previous_accuracy,
                initial_accuracy,
                tie_counts["total_groups"] > 0
                and tie_counts["all_equal_reward_groups"] == tie_counts["total_groups"],
                tie_counts["total_groups"] > 0
                and tie_counts["any_equal_reward_groups"] == tie_counts["total_groups"],
                tie_counts["total_groups"] > 0
                and tie_counts["confidence_tie_groups"] == tie_counts["total_groups"],
            )
            flags["sampled_gradient_zero"] = (
                sampled_gradient is not None
                and all(value == 0 for value in sampled_gradient.values())
            )
            trace.append(
                {
                    "step": step,
                    "weights": {
                        action.action_id: str(weight)
                        for action, weight in zip(
                            distribution.space.actions, distribution.values
                        )
                    },
                    "active_actions": [
                        action.action_id
                        for action, weight in zip(
                            distribution.space.actions, distribution.values
                        )
                        if weight > 0
                    ],
                    "metrics": metrics.as_dict(),
                    "gradient_expected": {
                        action_id: str(value)
                        for action_id, value in closed_form.items()
                    },
                    "gradient_sampled": (
                        {
                            action_id: str(value)
                            for action_id, value in sampled_gradient.items()
                        }
                        if sampled_gradient is not None
                        else None
                    ),
                    "group_ties": tie_counts,
                    "groups": group_records,
                    "static_reward_gap": str(static_max - metrics.expected_objective),
                    "static_accuracy_gap": str(
                        accuracy_max - metrics.expected_accuracy
                    ),
                    "flags": flags,
                    "clipped_actions": clipped_actions,
                    "next_weights": next_weights,
                }
            )
            previous_accuracy = metrics.expected_accuracy
            distribution = next_distribution
        return trace

    def _analyse_trace(
        self, trace: list[dict[str, Any]], static: dict[str, Any]
    ) -> dict[str, Any]:
        by_kind: dict[str, list[int]] = {kind: [] for kind in _TRACE_FLAG_KINDS}
        for record in trace:
            for kind in _TRACE_FLAG_KINDS:
                if record["flags"].get(kind):
                    by_kind[kind].append(record["step"])
        degeneration_steps = sorted(
            {
                step
                for kind in _DEGENERATION_KINDS
                for step in by_kind[kind]
            }
        )
        first_degeneration = None
        if degeneration_steps:
            first_step = degeneration_steps[0]
            first_record = trace[first_step]
            first_degeneration = {
                "step": first_step,
                "kinds": [
                    kind
                    for kind in _DEGENERATION_KINDS
                    if first_record["flags"].get(kind)
                ],
            }
        signal_loss_steps = by_kind["zero_expected_gradient"]
        first_signal_loss = (
            {
                "step": signal_loss_steps[0],
                "gradient_expected": trace[signal_loss_steps[0]]["gradient_expected"],
            }
            if signal_loss_steps
            else None
        )
        objectives = [
            Fraction(record["metrics"]["expected_objective"]) for record in trace
        ]
        accuracies = [
            Fraction(record["metrics"]["expected_accuracy"]) for record in trace
        ]
        static_max = Fraction(static["max_expected_reward"])
        accuracy_max = Fraction(static["accuracy_optimal_max"])
        best_step = max(range(len(trace)), key=lambda index: objectives[index])
        terminal = trace[-1]
        terminal_objective = objectives[-1]
        terminal_accuracy = accuracies[-1]
        first = trace[0]
        return {
            "first_degeneration": first_degeneration,
            "first_signal_loss": first_signal_loss,
            "degeneration_or_signal_steps_by_kind": by_kind,
            "initial_gradient_expected": first["gradient_expected"],
            "terminal_gradient_expected": terminal["gradient_expected"],
            "initial_sampled_gradient": first.get("gradient_sampled"),
            "initial_gradient_bias_l2_squared": first.get("gradient_bias_l2_squared"),
            "terminal_gradient_bias_l2_squared": terminal.get(
                "gradient_bias_l2_squared"
            ),
            "initial_gradient_variance_trace": first.get("gradient_variance_trace"),
            "terminal_gradient_variance_trace": terminal.get(
                "gradient_variance_trace"
            ),
            "initial_gradient_squared_signal_to_noise": first.get(
                "gradient_squared_signal_to_noise"
            ),
            "terminal_gradient_squared_signal_to_noise": terminal.get(
                "gradient_squared_signal_to_noise"
            ),
            "initial_confidence_conditional_variance": first.get(
                "confidence_conditional_variance"
            ),
            "terminal_confidence_conditional_variance": terminal.get(
                "confidence_conditional_variance"
            ),
            "initial_objective": str(objectives[0]),
            "best_objective": str(objectives[best_step]),
            "best_objective_step": best_step,
            "terminal_objective": str(terminal_objective),
            "objective_change": str(terminal_objective - objectives[0]),
            "terminal_accuracy": str(terminal_accuracy),
            "max_accuracy": str(max(accuracies)),
            "terminal_weights": terminal["weights"],
            "terminal_metrics": terminal["metrics"],
            "static_max_expected_reward": str(static_max),
            "static_accuracy_optimal_max": str(accuracy_max),
            "terminal_static_reward_gap": str(static_max - terminal_objective),
            "best_static_reward_gap": str(static_max - objectives[best_step]),
            "terminal_static_accuracy_gap": str(accuracy_max - terminal_accuracy),
            "reached_static_reward_optimum": terminal_objective == static_max,
            "reached_static_accuracy_optimum": terminal_accuracy == accuracy_max,
            "terminal_static_optimum_action": static["chosen_action"],
            "terminal_is_static_optimum_vertex": (
                terminal["weights"].get(static["chosen_action"]) == "1"
            ),
        }

    def _static_vs_iterative(
        self, arm_results: list[dict[str, Any]]
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for result in arm_results:
            arm = result["arm"]
            static = result["static_optimum"]
            exact = result["exact_reference"]["analysis"]
            mc = result["monte_carlo"]["analysis"]
            rows.append(
                {
                    "arm_id": arm["arm_id"],
                    "reward_id": arm["reward"]["id"],
                    "baseline": arm["baseline"],
                    "confidence_mode": arm["confidence_mode"],
                    "static_chosen_action": static["chosen_action"],
                    "static_max_expected_reward": static["max_expected_reward"],
                    "static_accuracy_optimal_max": static["accuracy_optimal_max"],
                    "exact_terminal_objective": exact["terminal_objective"],
                    "exact_terminal_static_reward_gap": exact[
                        "terminal_static_reward_gap"
                    ],
                    "exact_reached_static_reward_optimum": exact[
                        "reached_static_reward_optimum"
                    ],
                    "exact_reached_static_accuracy_optimum": exact[
                        "reached_static_accuracy_optimum"
                    ],
                    "mc_terminal_objective": mc["terminal_objective"],
                    "mc_terminal_static_reward_gap": mc[
                        "terminal_static_reward_gap"
                    ],
                    "mc_reached_static_reward_optimum": mc[
                        "reached_static_reward_optimum"
                    ],
                    "mc_reached_static_accuracy_optimum": mc[
                        "reached_static_accuracy_optimum"
                    ],
                }
            )
        return {
            "note": (
                "The static optimum is the exact best vertex of the finite linear "
                "objective; reaching it is an optimisation outcome, not a consequence "
                "of it being the Bayes act."
            ),
            "rows": rows,
        }


class PolicyOptimizationRecommendation:
    """Turns observed exact/MC trajectories into one ticket-level T5 choice."""

    def build(self, arm_results: list[dict[str, Any]]) -> dict[str, Any]:
        by_spec = {result["arm"]["arm_id"]: result for result in arm_results}
        originals = [
            result for result in arm_results if result["arm"]["is_original_rlcr"]
        ]
        if not originals:
            return {
                "choice": "insufficient_evidence",
                "preferred_arm": None,
                "preferred_arm_changed_components": [],
                "preferred_arm_is_bundled": False,
                "single_component_estimator_arms": [],
                "bundled_change_note": "",
                "rationale": "未声明原 RLCR 臂（论文奖励 + self-inclusive + 采样置信度），无法比较。",
                "estimator_benefit_arms": [],
                "reward_benefit_arms": [],
                "adverse_reward_arms": [],
                "comparisons": [],
            }

        def is_paper_reward(result: dict[str, Any]) -> bool:
            return result["arm"]["reward"]["kind"] == OptimizationRewardKind.PAPER_CODE.value

        def estimator_changed(result: dict[str, Any]) -> bool:
            arm = result["arm"]
            return (
                arm["baseline"] != BaselineKind.SELF_INCLUSIVE.value
                or arm["confidence_mode"] != ConfidenceMode.SAMPLED.value
            )

        def reward_changed(result: dict[str, Any]) -> bool:
            return not is_paper_reward(result)

        def arm_changed_components(result: dict[str, Any]) -> list[str]:
            arm = result["arm"]
            components: list[str] = []
            if arm["baseline"] != BaselineKind.SELF_INCLUSIVE.value:
                components.append("baseline")
            if arm["confidence_mode"] != ConfidenceMode.SAMPLED.value:
                components.append("confidence_mode")
            return components

        def estimator_reference(result: dict[str, Any]) -> dict[str, Any] | None:
            reward_id = result["arm"]["reward"]["id"]
            for candidate in arm_results:
                if (
                    candidate["arm"]["reward"]["id"] == reward_id
                    and candidate["arm"]["baseline"]
                    == BaselineKind.SELF_INCLUSIVE.value
                    and candidate["arm"]["confidence_mode"]
                    == ConfidenceMode.SAMPLED.value
                ):
                    return candidate
            return None

        def paper_reference(result: dict[str, Any]) -> dict[str, Any] | None:
            baseline = result["arm"]["baseline"]
            mode = result["arm"]["confidence_mode"]
            for candidate in arm_results:
                if (
                    is_paper_reward(candidate)
                    and candidate["arm"]["baseline"] == baseline
                    and candidate["arm"]["confidence_mode"] == mode
                ):
                    return candidate
            return None

        blocking_kinds = (
            "low_confidence_degenerate",
            "accuracy_dropped",
            "accuracy_below_initial",
        )

        def first_blocking_step(analysis: dict[str, Any]) -> int | None:
            steps = [
                step
                for kind in blocking_kinds
                for step in analysis["degeneration_or_signal_steps_by_kind"][kind]
            ]
            return min(steps) if steps else None

        comparisons: list[dict[str, Any]] = []
        estimator_benefit_arms: list[str] = []
        reward_benefit_arms: list[str] = []
        adverse_reward_arms: list[str] = []

        for result in arm_results:
            arm = result["arm"]
            exact = result["exact_reference"]["analysis"]
            mc = result["monte_carlo"]["analysis"]
            if estimator_changed(result):
                reference = estimator_reference(result)
                if reference is not None and reference is not result:
                    ref_exact = reference["exact_reference"]["analysis"]
                    ref_mc = reference["monte_carlo"]["analysis"]
                    exact_delta = Fraction(exact["terminal_objective"]) - Fraction(
                        ref_exact["terminal_objective"]
                    )
                    mc_delta = Fraction(mc["terminal_objective"]) - Fraction(
                        ref_mc["terminal_objective"]
                    )
                    accuracy_delta = Fraction(exact["terminal_accuracy"]) - Fraction(
                        ref_exact["terminal_accuracy"]
                    )
                    bias_candidate = exact_rational.parse(
                        exact["initial_gradient_bias_l2_squared"]
                    )
                    bias_reference = exact_rational.parse(
                        ref_exact["initial_gradient_bias_l2_squared"]
                    )
                    variance_candidate = exact_rational.parse(
                        exact["initial_gradient_variance_trace"]
                    )
                    variance_reference = exact_rational.parse(
                        ref_exact["initial_gradient_variance_trace"]
                    )
                    candidate_signal_step = (
                        None
                        if exact["first_signal_loss"] is None
                        else exact["first_signal_loss"]["step"]
                    )
                    reference_signal_step = (
                        None
                        if ref_exact["first_signal_loss"] is None
                        else ref_exact["first_signal_loss"]["step"]
                    )
                    signal_worse = candidate_signal_step is not None and (
                        reference_signal_step is None
                        or candidate_signal_step < reference_signal_step
                    )
                    signal_not_worse = not signal_worse
                    candidate_degeneration_step = first_blocking_step(exact)
                    reference_degeneration_step = first_blocking_step(ref_exact)
                    degeneration_not_worse = not (
                        candidate_degeneration_step is not None
                        and (
                            reference_degeneration_step is None
                            or candidate_degeneration_step < reference_degeneration_step
                        )
                    )
                    bias_improved = (
                        bias_candidate is not None
                        and bias_reference is not None
                        and bias_candidate < bias_reference
                    )
                    bias_not_worse = (
                        bias_candidate is not None
                        and bias_reference is not None
                        and bias_candidate <= bias_reference
                    )
                    variance_lower = (
                        variance_candidate is not None
                        and variance_reference is not None
                        and variance_candidate < variance_reference
                    )
                    objective_gain = (
                        exact_delta > 0
                        or accuracy_delta > 0
                        or (
                            exact_delta == 0
                            and accuracy_delta == 0
                            and bias_not_worse
                            and variance_lower
                        )
                    )
                    beneficial = (
                        objective_gain
                        and accuracy_delta >= 0
                        and degeneration_not_worse
                        and not signal_worse
                    )
                    changed_components = arm_changed_components(result)
                    comparison = {
                        "comparison_kind": "estimator",
                        "arm_id": arm["arm_id"],
                        "reward_id": arm["reward"]["id"],
                        "reference_arm_id": reference["arm"]["arm_id"],
                        "changed_components": changed_components,
                        "bundled_change": len(changed_components) > 1,
                        "exact_terminal_objective_delta": str(exact_delta),
                        "monte_carlo_terminal_objective_delta": str(mc_delta),
                        "terminal_accuracy_delta": str(accuracy_delta),
                        "bias_l2_candidate": (
                            str(bias_candidate) if bias_candidate is not None else None
                        ),
                        "bias_l2_reference": (
                            str(bias_reference) if bias_reference is not None else None
                        ),
                        "variance_trace_candidate": (
                            str(variance_candidate)
                            if variance_candidate is not None
                            else None
                        ),
                        "variance_trace_reference": (
                            str(variance_reference)
                            if variance_reference is not None
                            else None
                        ),
                        "variance_lower": variance_lower,
                        "bias_improved": bias_improved,
                        "signal_not_worse": signal_not_worse,
                        "signal_worse": signal_worse,
                        "degeneration_not_worse": degeneration_not_worse,
                        "beneficial": beneficial,
                    }
                    comparisons.append(comparison)
                    if beneficial:
                        estimator_benefit_arms.append(arm["arm_id"])
            if reward_changed(result):
                reference = paper_reference(result)
                if reference is not None and reference is not result:
                    ref_exact = reference["exact_reference"]["analysis"]
                    ref_mc = reference["monte_carlo"]["analysis"]
                    accuracy_delta = Fraction(exact["terminal_accuracy"]) - Fraction(
                        ref_exact["terminal_accuracy"]
                    )
                    calibration_delta = Fraction(
                        exact["terminal_metrics"]["marginal_calibration_gap"]
                    ) - Fraction(
                        ref_exact["terminal_metrics"]["marginal_calibration_gap"]
                    )
                    accuracy_drop_steps = exact[
                        "degeneration_or_signal_steps_by_kind"
                    ]["accuracy_dropped"]
                    paper_accuracy_drop_steps = ref_exact[
                        "degeneration_or_signal_steps_by_kind"
                    ]["accuracy_dropped"]
                    new_accuracy_drop = bool(accuracy_drop_steps) and not bool(
                        paper_accuracy_drop_steps
                    )
                    candidate_signal_step = (
                        None
                        if exact["first_signal_loss"] is None
                        else exact["first_signal_loss"]["step"]
                    )
                    reference_signal_step = (
                        None
                        if ref_exact["first_signal_loss"] is None
                        else ref_exact["first_signal_loss"]["step"]
                    )
                    signal_worse = candidate_signal_step is not None and (
                        reference_signal_step is None
                        or candidate_signal_step < reference_signal_step
                    )
                    margin = Fraction(1, 100)
                    avoids_degeneration = (
                        exact["first_degeneration"] is None
                        and ref_exact["first_degeneration"] is not None
                    ) or len(
                        [
                            step
                            for kinds in exact[
                                "degeneration_or_signal_steps_by_kind"
                            ].values()
                            for step in kinds
                        ]
                    ) < len(
                        [
                            step
                            for kinds in ref_exact[
                                "degeneration_or_signal_steps_by_kind"
                            ].values()
                            for step in kinds
                        ]
                    )
                    reward_benefit = (
                        (
                            accuracy_delta >= margin
                            or calibration_delta <= -margin
                            or (
                                exact["reached_static_accuracy_optimum"]
                                and not ref_exact["reached_static_accuracy_optimum"]
                            )
                            or avoids_degeneration
                        )
                        and not new_accuracy_drop
                        and not signal_worse
                        and accuracy_delta >= 0
                    )
                    adverse = new_accuracy_drop or signal_worse or accuracy_delta < 0
                    comparison = {
                        "comparison_kind": "reward",
                        "arm_id": arm["arm_id"],
                        "reward_id": arm["reward"]["id"],
                        "reference_arm_id": reference["arm"]["arm_id"],
                        "terminal_accuracy_delta": str(accuracy_delta),
                        "marginal_calibration_gap_delta": str(calibration_delta),
                        "accuracy_materiality_margin": str(margin),
                        "new_accuracy_drop": new_accuracy_drop,
                        "avoids_degeneration": avoids_degeneration,
                        "signal_worse": signal_worse,
                        "reward_beneficial": reward_benefit,
                        "adverse": adverse,
                    }
                    comparisons.append(comparison)
                    if reward_benefit:
                        reward_benefit_arms.append(arm["arm_id"])
                    if adverse:
                        adverse_reward_arms.append(arm["arm_id"])

        # Deduplicate while preserving deterministic order.
        estimator_benefit_arms = list(dict.fromkeys(estimator_benefit_arms))
        reward_benefit_arms = list(dict.fromkeys(reward_benefit_arms))
        adverse_reward_arms = list(dict.fromkeys(adverse_reward_arms))

        original = originals[0]
        original_exact = original["exact_reference"]["analysis"]
        original_mc = original["monte_carlo"]["analysis"]
        original_zero_signal = original_exact["first_signal_loss"] is not None and (
            original_exact["first_signal_loss"]["step"] == 0
        )

        def rank_estimator_arm(arm_id: str) -> tuple[Any, ...]:
            analysis = by_spec[arm_id]["exact_reference"]["analysis"]
            bias = exact_rational.parse(analysis["initial_gradient_bias_l2_squared"])
            variance = exact_rational.parse(analysis["initial_gradient_variance_trace"])
            mc_terminal = Fraction(
                by_spec[arm_id]["monte_carlo"]["analysis"]["terminal_objective"]
            )
            return (
                -Fraction(analysis["terminal_objective"]),
                bias if bias is not None else Fraction(10**9),
                variance if variance is not None else Fraction(10**9),
                -mc_terminal,
                arm_id,
            )

        preferred_arm: str | None
        if estimator_benefit_arms and reward_benefit_arms:
            choice = "both"
            candidates = [
                arm_id
                for arm_id in estimator_benefit_arms
                if arm_id in reward_benefit_arms
            ] or estimator_benefit_arms
            preferred_arm = sorted(candidates, key=rank_estimator_arm)[0]
        elif estimator_benefit_arms:
            choice = "candidate_estimator"
            paper_candidates = [
                arm_id
                for arm_id in estimator_benefit_arms
                if is_paper_reward(by_spec[arm_id])
            ]
            pool = paper_candidates or estimator_benefit_arms
            preferred_arm = sorted(pool, key=rank_estimator_arm)[0]
        elif reward_benefit_arms:
            choice = "candidate_reward"
            preferred_arm = reward_benefit_arms[0]
        else:
            preferred_arm = None
            if original_zero_signal:
                choice = "insufficient_evidence"
            else:
                choice = "keep_original"

        preferred_changed_components = (
            arm_changed_components(by_spec[preferred_arm])
            if preferred_arm is not None
            else []
        )
        preferred_is_bundled = len(preferred_changed_components) > 1
        single_component_estimator_arms = [
            result["arm"]["arm_id"]
            for result in arm_results
            if is_paper_reward(result)
            and estimator_changed(result)
            and len(arm_changed_components(result)) == 1
        ]
        ranking_rule = (
            "统一排名规则依次比较精确终态目标（降序）、初始梯度偏差 L2²（升序）、"
            "初始梯度方差（升序）、MC 终态目标（降序）与臂名（升序），"
            "捆绑臂与单组件臂在同一候选池中比较"
        )
        bundled_change_note = ""
        if preferred_arm is not None and preferred_is_bundled:
            single_text = (
                "、".join(single_component_estimator_arms)
                if single_component_estimator_arms
                else "无"
            )
            bundled_change_note = (
                f"首选 {preferred_arm} 同时改变 "
                + " 与 ".join(preferred_changed_components)
                + "（捆绑改动），不能把收益单独归因于某一组件；"
                + f"同奖励下的单组件臂为 {single_text}，其中单独改 baseline 与"
                + "单独改 confidence_mode 的结果分别给出单组件证据；"
                + f"选择按{ranking_rule}得出，捆绑优先不代表单组件臂没有独立收益，"
                + "报告同时保留单组件对照。"
            )
        elif preferred_arm is not None:
            bundled_change_note = (
                f"首选 {preferred_arm} 仅改变 "
                + ("、".join(preferred_changed_components) or "无")
                + f"（单组件改动，非捆绑）；选择按{ranking_rule}得出。"
            )

        if estimator_benefit_arms:
            estimator_text = "；".join(
                f"{item['arm_id']} 相对 {item['reference_arm_id']} "
                f"精确终态目标差 {exact_rational.display(item['exact_terminal_objective_delta'])}、"
                f"MC 终态目标差 {exact_rational.display(item['monte_carlo_terminal_objective_delta'])}、"
                f"偏差 L2² {exact_rational.display(item['bias_l2_reference'])}→{exact_rational.display(item['bias_l2_candidate'])}、"
                f"初始方差 {exact_rational.display(item['variance_trace_reference'])}→{exact_rational.display(item['variance_trace_candidate'])}"
                for item in comparisons
                if item.get("comparison_kind") == "estimator"
                and item.get("arm_id") in estimator_benefit_arms
            )
            estimator_text += f"；首选 {preferred_arm}"
        else:
            estimator_text = "没有候选估计器臂在相同奖励下稳定优于原方案"
        if reward_benefit_arms:
            reward_text = (
                "候选奖励观察到收益：" + "、".join(reward_benefit_arms)
            )
        elif adverse_reward_arms:
            reward_text = (
                "候选奖励未显示稳定收益且观察到退化/准确率下降："
                + "、".join(adverse_reward_arms)
            )
        else:
            reward_text = "候选奖励未显示稳定准确率或校准收益"
        rationale = (
            f"原方案精确终态目标 {original_exact['terminal_objective']}、"
            f"MC 终态目标 {original_mc['terminal_objective']}；"
            f"估计器对照：{estimator_text}；奖励对照：{reward_text}。"
        )
        if choice == "insufficient_evidence":
            rationale += "原方案在初始即出现零期望梯度，候选估计器轨迹与统计不可区分，证据不足。"
        if bundled_change_note:
            rationale += bundled_change_note
        return {
            "choice": choice,
            "preferred_arm": preferred_arm,
            "preferred_arm_changed_components": preferred_changed_components,
            "preferred_arm_is_bundled": preferred_is_bundled,
            "single_component_estimator_arms": single_component_estimator_arms,
            "bundled_change_note": bundled_change_note,
            "rationale": rationale,
            "original_arm": original["arm"]["arm_id"],
            "estimator_benefit_arms": estimator_benefit_arms,
            "reward_benefit_arms": reward_benefit_arms,
            "adverse_reward_arms": adverse_reward_arms,
            "comparisons": comparisons,
        }
