"""Frozen-rollout policy-gradient estimators with exact rational enumeration.

The rules of this module belong to the research core: a frozen policy, an
enumerable confidence channel, group baselines, and the resulting gradient
estimators. No command-line, JSON, or file-format concern appears here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import product
from typing import Protocol

from microscopium import Condition, Lean, Relation, check

from cygnus.audit.evaluation import RewardSpec
from cygnus.audit.model import (
    AuditDeclarationError,
    EnvironmentKind,
    JointWitness,
    SolveSegment,
)


class BaselineKind(Enum):
    """Group-baseline estimators compared on one frozen sample."""

    SELF_INCLUSIVE = "self_inclusive"
    SCALE_COMPENSATED = "scale_compensated"
    LEAVE_ONE_OUT = "leave_one_out"

    @property
    def label_zh(self) -> str:
        if self is BaselineKind.SELF_INCLUSIVE:
            return "self-inclusive 组均值"
        if self is BaselineKind.SCALE_COMPENSATED:
            return "K/(K-1) 尺度补偿"
        return "leave-one-out"


class ConfidenceMode(Enum):
    """Whether confidence is sampled or integrated exactly (Rao–Blackwellised)."""

    SAMPLED = "sampled"
    EXACT_EXPECTATION = "exact_expectation"


@dataclass(frozen=True)
class ConfidenceLaw:
    """A finite confidence law ``Q | (y, u)`` over rational grid points."""

    support: tuple[tuple[Fraction, Fraction], ...]

    def __post_init__(self) -> None:
        if not self.support:
            raise AuditDeclarationError("confidence law support must be non-empty")
        total = sum((weight for _, weight in self.support), Fraction(0))
        if total != 1:
            raise AuditDeclarationError(
                f"confidence law weights must sum to 1, got {total}"
            )
        seen: set[Fraction] = set()
        for value, weight in self.support:
            if not 0 <= value <= 1:
                raise AuditDeclarationError("confidence values must lie in [0, 1]")
            if weight <= 0:
                raise AuditDeclarationError("confidence law weights must be positive")
            if value in seen:
                raise AuditDeclarationError("confidence law support must not repeat a value")
            seen.add(value)

    @classmethod
    def point(cls, value: Fraction) -> "ConfidenceLaw":
        """A deterministic scoring channel: one confidence per solve segment."""

        return cls(((value, Fraction(1)),))

    @property
    def is_deterministic(self) -> bool:
        return len(self.support) == 1

    def draw(self, rng: random.Random) -> Fraction:
        threshold = Fraction(rng.random()).limit_denominator(10**9)
        cumulative = Fraction(0)
        for value, weight in self.support:
            cumulative += weight
            if threshold < cumulative:
                return value
        return self.support[-1][0]


@dataclass(frozen=True)
class RolloutAtom:
    """One enumerable rollout atom: solve segment, score, weight, confidence law."""

    segment: SolveSegment
    log_prob_score: Fraction
    weight: Fraction
    confidence: ConfidenceLaw

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise AuditDeclarationError("rollout atom weight must be positive")


@dataclass(frozen=True)
class FrozenRolloutPolicy:
    """A frozen finite policy ``π_θ`` at one policy point, before any update."""

    group_size: int
    atoms: tuple[RolloutAtom, ...]

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise AuditDeclarationError("group_size must be at least 2 for LOO baselines")
        if not self.atoms:
            raise AuditDeclarationError("frozen policy must declare rollout atoms")
        total = sum((atom.weight for atom in self.atoms), Fraction(0))
        if total != 1:
            raise AuditDeclarationError(
                f"rollout atom weights must sum to 1, got {total}"
            )

    @property
    def has_enumerable_confidence(self) -> bool:
        return any(not atom.confidence.is_deterministic for atom in self.atoms)


@dataclass(frozen=True)
class RolloutRealisation:
    """A realised rollout: segment, score, outcome, confidence, and law weight."""

    atom: RolloutAtom
    outcome: int
    confidence: Fraction | None
    weight: Fraction


@dataclass(frozen=True)
class GroupRealisation:
    """One frozen group of ``K`` rollouts drawn under one seed/stream order."""

    rollouts: tuple[RolloutRealisation, ...]
    weight: Fraction


class OutcomeSampler:
    """Resolves the outcome law of a solve segment under the declared environment.

    A deterministic verifier is consulted exactly once per solve segment and the
    result is cached; only a stochastic latent-correctness environment contributes
    genuine outcome draws.
    """

    def __init__(self, witness: JointWitness) -> None:
        self.witness = witness
        self._cache: dict[str, int] = {}
        self.verifier_calls = 0
        self.stochastic_outcome_draws = 0

    def law(self, segment: SolveSegment) -> tuple[tuple[int, Fraction], ...]:
        if self.witness.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            return ((self._deterministic_outcome(segment), Fraction(1)),)
        assert self.witness.latent_environment is not None
        rate = self.witness.latent_environment.law_for(segment).success_prob
        if rate == 0:
            return ((0, Fraction(1)),)
        if rate == 1:
            return ((1, Fraction(1)),)
        return ((1, rate), (0, 1 - rate))

    def draw(self, segment: SolveSegment, rng: random.Random) -> int:
        law = self.law(segment)
        if len(law) == 1:
            return law[0][0]
        self.stochastic_outcome_draws += 1
        uniform = Fraction(rng.random()).limit_denominator(10**9)
        return law[0][0] if uniform < law[0][1] else law[1][0]

    def _deterministic_outcome(self, segment: SolveSegment) -> int:
        assert self.witness.verifier is not None
        key = segment.segment_id
        if key not in self._cache:
            self._cache[key] = self.witness.verifier.outcome(segment)
            self.verifier_calls += 1
        return self._cache[key]


class RolloutExpander:
    """Enumerates the frozen rollout law, optionally integrating confidence exactly."""

    def __init__(self, outcomes: OutcomeSampler) -> None:
        self.outcomes = outcomes

    def expand(
        self, policy: FrozenRolloutPolicy, mode: ConfidenceMode
    ) -> tuple[RolloutRealisation, ...]:
        realisations: list[RolloutRealisation] = []
        for atom in policy.atoms:
            for outcome, outcome_weight in self.outcomes.law(atom.segment):
                for confidence, confidence_weight in self._confidence(atom, mode):
                    realisations.append(
                        RolloutRealisation(
                            atom=atom,
                            outcome=outcome,
                            confidence=confidence,
                            weight=atom.weight * outcome_weight * confidence_weight,
                        )
                    )
        return tuple(realisations)

    @staticmethod
    def _confidence(
        atom: RolloutAtom, mode: ConfidenceMode
    ) -> tuple[tuple[Fraction | None, Fraction], ...]:
        if mode is ConfidenceMode.EXACT_EXPECTATION:
            return ((None, Fraction(1)),)
        return tuple(atom.confidence.support)


class FrozenGroupSampler:
    """Draws frozen groups either by exact enumeration or by Monte Carlo."""

    def __init__(self, expander: RolloutExpander) -> None:
        self.expander = expander

    def enumerate_groups(
        self, policy: FrozenRolloutPolicy, mode: ConfidenceMode
    ) -> tuple[GroupRealisation, ...]:
        expanded = self.expander.expand(policy, mode)
        groups: list[GroupRealisation] = []
        for draw in product(expanded, repeat=policy.group_size):
            weight = Fraction(1)
            for item in draw:
                weight *= item.weight
            groups.append(GroupRealisation(rollouts=draw, weight=weight))
        return tuple(groups)

    def enumeration_budget(
        self, policy: FrozenRolloutPolicy, mode: ConfidenceMode
    ) -> int:
        """Number of leaf realisations per rollout under exact enumeration."""

        return len(self.expander.expand(policy, mode))

    def mc_feasibility(
        self, policy: FrozenRolloutPolicy, mode: ConfidenceMode
    ) -> tuple[int, bool]:
        """Leaves-per-rollout and whether Monte Carlo is cheaper than enumeration.

        At a fixed rollout budget the exact arm enumerates every confidence/outcome
        branch at once; Monte Carlo is the cheaper evaluation only when the branch
        count exceeds the number of replicates one can afford per rollout.
        """

        leaves = self.enumeration_budget(policy, mode)
        return leaves, leaves > policy.group_size ** 2

    def sample_groups(
        self,
        policy: FrozenRolloutPolicy,
        mode: ConfidenceMode,
        replicates: int,
        seed: int,
    ) -> tuple[GroupRealisation, ...]:
        if replicates < 1:
            raise AuditDeclarationError("monte carlo replicates must be positive")
        rng = random.Random(seed)
        # Shared frozen sample: rollout identity, outcome and confidence are drawn
        # from the same stream for every arm; only the exact-expectation arm replaces
        # the realised confidence by its conditional mean afterwards.
        groups: list[GroupRealisation] = []
        for _ in range(replicates):
            rollouts: list[RolloutRealisation] = []
            for _ in range(policy.group_size):
                # Draw the atom by weight only (not by an already-expanded leaf), so
                # that every arm sees the same rollout identities under one seed.
                atom = self._draw_atom(policy, rng)
                outcome = self.expander.outcomes.draw(atom.segment, rng)
                confidence = atom.confidence.draw(rng)
                rollouts.append(
                    RolloutRealisation(
                        atom=atom,
                        outcome=outcome,
                        confidence=(
                            None if mode is ConfidenceMode.EXACT_EXPECTATION else confidence
                        ),
                        weight=Fraction(1, replicates),
                    )
                )
            groups.append(GroupRealisation(rollouts=tuple(rollouts), weight=Fraction(1, replicates)))
        return tuple(groups)

    @staticmethod
    def _draw_atom(policy: FrozenRolloutPolicy, rng: random.Random) -> RolloutAtom:
        threshold = Fraction(rng.random()).limit_denominator(10**9)
        cumulative = Fraction(0)
        for atom in policy.atoms:
            cumulative += atom.weight
            if threshold < cumulative:
                return atom
        return policy.atoms[-1]


class GroupRewardEvaluator:
    """Turns a realised rollout into its (possibly conditional) expected reward."""

    def __init__(self, outcomes: OutcomeSampler, reward: RewardSpec) -> None:
        self.outcomes = outcomes
        self.reward = reward

    def expected_reward(self, atom: RolloutAtom) -> Fraction:
        total = Fraction(0)
        for outcome, outcome_weight in self.outcomes.law(atom.segment):
            for confidence, confidence_weight in atom.confidence.support:
                total += (
                    outcome_weight
                    * confidence_weight
                    * self.reward.evaluate(outcome, confidence)
                )
        return total

    def realised_reward(self, realisation: RolloutRealisation) -> Fraction:
        if realisation.confidence is None:
            # Exact confidence expectation conditional on the frozen realisation.
            return sum(
                (
                    confidence_weight
                    * self.reward.evaluate(realisation.outcome, confidence)
                    for confidence, confidence_weight in realisation.atom.confidence.support
                ),
                Fraction(0),
            )
        return self.reward.evaluate(realisation.outcome, realisation.confidence)

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_rao_blackwell_variance_drop",
        ),
        relation=Relation(
            id="training.estimator.reward_variance.audit_rao_blackwell_variance_drop",
            property="Provide within-segment variance before multiplication by slice mass.",
            conditions=(Condition("domain", "Positive segment mass, finite reward law. Specialize G to reward."),),
            mapping={
                "P": "policy with outcome and confidence draws",
                "Y": "segment id",
                "G": "reward",
                "m": "segment reward mean",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_weighted_baselines_measure_their_unbiasedness_condition_exactly",
            ),
        ),
    )
    def reward_variance(self, policy: FrozenRolloutPolicy, segment: SolveSegment) -> Fraction:
        """Exact variance of ``R`` within one solve-segment slice of the policy."""

        first = Fraction(0)
        second = Fraction(0)
        mass = Fraction(0)
        for atom in policy.atoms:
            if atom.segment.segment_id != segment.segment_id:
                continue
            for outcome, outcome_weight in self.outcomes.law(atom.segment):
                for confidence, confidence_weight in atom.confidence.support:
                    weight = atom.weight * outcome_weight * confidence_weight
                    value = self.reward.evaluate(outcome, confidence)
                    mass += weight
                    first += weight * value
                    second += weight * value ** 2
        if mass == 0:
            return Fraction(0)
        mean = first / mass
        return second / mass - mean ** 2


@dataclass(frozen=True)
class WeightedBaselineSpec:
    """A normalised weighted group baseline ``b = Σ_j w_j R_j / Σ_j w_j``."""

    weights: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if not self.weights:
            raise AuditDeclarationError("weighted baseline needs at least one weight")
        if any(weight < 0 for weight in self.weights):
            raise AuditDeclarationError("weighted baseline weights must be nonnegative")
        if sum(self.weights, Fraction(0)) <= 0:
            raise AuditDeclarationError("weighted baseline weights must not all vanish")

    @classmethod
    def from_rule(
        cls, group: GroupRealisation, rule: "WeightingRule"
    ) -> "WeightedBaselineSpec":
        return cls(tuple(rule.weight(item) for item in group.rollouts))

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_weighted_baseline_unbiased_iff",
        ),
        relation=Relation(
            id="training.estimator.baseline.audit_weighted_baseline_unbiased_iff",
            property="Form the weighted reward sum divided by W.",
            conditions=(Condition("domain", "Exchangeable finite group, K > 0, common diagonal g, W nonzero."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
                "w": "per-rollout weights",
                "W": "sum of weights",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_weighted_baselines_measure_their_unbiasedness_condition_exactly",
            ),
        ),
    )
    def baseline(self, rewards: tuple[Fraction, ...]) -> Fraction:
        return sum(
            (weight * value for weight, value in zip(self.weights, rewards)), Fraction(0)
        ) / sum(self.weights, Fraction(0))


class WeightingRule(Protocol):
    """Interface for declared baseline weights."""

    def weight(self, realisation: RolloutRealisation) -> Fraction:
        raise NotImplementedError

    @property
    def description(self) -> str:
        raise NotImplementedError


class UniformWeighting(WeightingRule):
    """Uniform weights: the plain group mean as a special weighted baseline."""

    def weight(self, realisation: RolloutRealisation) -> Fraction:
        return Fraction(1)

    @property
    def description(self) -> str:
        return "uniform weights w_j = 1 (reduces to the self-inclusive group mean)"


class SegmentWeighting(WeightingRule):
    """Weights that depend on the rollout's own solve segment."""

    def __init__(self, weights: dict[str, Fraction]) -> None:
        if not weights:
            raise AuditDeclarationError("segment weighting needs explicit weights")
        self.weights = dict(weights)

    def weight(self, realisation: RolloutRealisation) -> Fraction:
        try:
            return self.weights[realisation.atom.segment.segment_id]
        except KeyError as exc:
            raise AuditDeclarationError(
                f"missing baseline weight for segment {realisation.atom.segment.segment_id!r}"
            ) from exc

    @property
    def description(self) -> str:
        return "weights w_j = w(y_j), a function of the rollout's own solve segment"


class ConfidenceWeighting(WeightingRule):
    """Weights ``1 + Q_j`` depending on the rollout's own confidence."""

    def weight(self, realisation: RolloutRealisation) -> Fraction:
        if realisation.confidence is None:
            raise AuditDeclarationError(
                "confidence weighting requires sampled confidence, not exact expectation"
            )
        return 1 + realisation.confidence

    @property
    def description(self) -> str:
        return "weights w_j = 1 + Q_j, a function of the rollout's own confidence"


@dataclass(frozen=True)
class ArmEvidence:
    """Diagnostic evidence attached to one arm's gradient statistics."""

    is_zero_signal: bool
    unbiasedness_status: str
    unbiasedness_detail: str
    conditional_variance: Fraction = Fraction(0)
    conditional_variance_share: Fraction | None = None
    exact_enumerated_groups: int = 0
    weighted_diagnostics: WeightedBaselineDiagnostics | None = None


@dataclass(frozen=True)
class ArmStatistics:
    """Exact gradient statistics of one estimator arm on the frozen sample."""

    arm_id: str
    baseline_label: str
    confidence_mode: ConfidenceMode
    expected_gradient: Fraction
    gradient_second_moment: Fraction
    target_gradient: Fraction
    bias: Fraction
    gradient_variance: Fraction
    squared_signal_to_noise: Fraction | None
    evidence: ArmEvidence

    @property
    def is_zero_signal(self) -> bool:
        return self.evidence.is_zero_signal

    @property
    def unbiasedness_status(self) -> str:
        return self.evidence.unbiasedness_status

    @property
    def unbiasedness_detail(self) -> str:
        return self.evidence.unbiasedness_detail

    @property
    def conditional_variance(self) -> Fraction:
        return self.evidence.conditional_variance

    @property
    def conditional_variance_share(self) -> Fraction | None:
        return self.evidence.conditional_variance_share

    @property
    def exact_enumerated_groups(self) -> int:
        return self.evidence.exact_enumerated_groups

    @property
    def weighted_diagnostics(self) -> WeightedBaselineDiagnostics | None:
        return self.evidence.weighted_diagnostics

    def as_dict(self) -> dict[str, object]:
        return {
            "arm_id": self.arm_id,
            "baseline": self.baseline_label,
            "confidence_mode": self.confidence_mode.value,
            "expected_gradient": str(self.expected_gradient),
            "target_gradient": str(self.target_gradient),
            "bias": str(self.bias),
            "gradient_second_moment": str(self.gradient_second_moment),
            "gradient_variance": str(self.gradient_variance),
            "squared_signal_to_noise": (
                None if self.squared_signal_to_noise is None else str(self.squared_signal_to_noise)
            ),
            "is_zero_signal": self.is_zero_signal,
            "unbiasedness_status": self.unbiasedness_status,
            "unbiasedness_detail": self.unbiasedness_detail,
            "conditional_variance": str(self.conditional_variance),
            "conditional_variance_share": (
                None if self.conditional_variance_share is None else str(self.conditional_variance_share)
            ),
            "enumerated_groups": self.exact_enumerated_groups,
            "weighted_diagnostics": (
                None if self.weighted_diagnostics is None else self.weighted_diagnostics.as_dict()
            ),
        }


@dataclass(frozen=True)
class MonteCarloStatistics:
    """Monte Carlo counterpart of an exactly enumerated arm."""

    arm_id: str
    replicates: int
    mean_gradient: Fraction
    variance_of_estimator: Fraction
    exact_gradient_variance: Fraction
    conditional_variance: Fraction
    conditional_variance_share: Fraction | None
    rollout_draws: int
    stochastic_outcome_replicates: int
    budget_note: str

    def as_dict(self) -> dict[str, object]:
        return {
            "arm_id": self.arm_id,
            "replicates": self.replicates,
            "mean_gradient": str(self.mean_gradient),
            "variance_of_estimator": str(self.variance_of_estimator),
            "exact_gradient_variance": str(self.exact_gradient_variance),
            "conditional_variance": str(self.conditional_variance),
            "conditional_variance_share": (
                None if self.conditional_variance_share is None else str(self.conditional_variance_share)
            ),
            "rollout_draws": self.rollout_draws,
            "stochastic_outcome_replicates": self.stochastic_outcome_replicates,
            "budget_note": self.budget_note,
        }


@dataclass(frozen=True)
class EstimatorComparison:
    """All estimator arms evaluated on the same frozen sample."""

    target_gradient: Fraction
    arms: tuple[ArmStatistics, ...]
    monte_carlo: tuple[MonteCarloStatistics, ...]
    verifier_calls: int

    def arm(self, arm_id: str) -> ArmStatistics:
        for item in self.arms:
            if item.arm_id == arm_id:
                return item
        raise KeyError(arm_id)


class GradientMomentAccumulator:
    """Accumulates ``E[G]`` and ``E[G²]`` over weighted frozen groups."""

    def __init__(self) -> None:
        self.weight_total = Fraction(0)
        self.expected = Fraction(0)
        self.second_moment = Fraction(0)
        self.count = 0

    def add(self, weight: Fraction, gradient: Fraction) -> None:
        self.weight_total += weight
        self.expected += weight * gradient
        self.second_moment += weight * gradient ** 2
        self.count += 1

    @property
    def mean(self) -> Fraction:
        if self.weight_total == 0:
            raise AuditDeclarationError("no frozen groups were evaluated")
        return self.expected / self.weight_total

    @property
    def moment(self) -> Fraction:
        return self.second_moment / self.weight_total

    @property
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Grid.EstimatorComparisonGrid",
            theorem="Frontier.Grid.grid_t4_snr_identity",
        ),
        relation=Relation(
            id="training.estimator.squared_signal_to_noise.grid_t4_snr_identity",
            property="Integer cross-products witness SNR squared = 25/28.",
            conditions=(Condition("domain", "T4 K=2 self-inclusive and LOO grid only, nonzero variance."),),
            mapping={
                "25/28": "mean squared divided by variance",
                "700": "28 times 25",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise",
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_zero_variance_groups_have_no_gradient_and_are_not_called_improvements",
            ),
        ),
    )
    def squared_signal_to_noise(self) -> Fraction | None:
        variance = self.moment - self.mean ** 2
        if variance == 0:
            return None
        return self.mean ** 2 / variance


class GradientEstimator:
    """Evaluates one baseline estimator on a frozen group."""

    def __init__(self, rewards: GroupRewardEvaluator) -> None:
        self.rewards = rewards

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_loo_unbiased",
        ),
        relation=Relation(
            id="training.estimator.group_gradient.audit_loo_unbiased",
            property="LEAVE_ONE_OUT recovers g.",
            conditions=(Condition("domain", "K > 1, equal diagonal expectations g, zero off-diagonal reward-score moments."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise",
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
            id="training.estimator.group_gradient.audit_self_inclusive_scaling",
            property="SELF_INCLUSIVE gives (K-1)g/K.",
            conditions=(Condition("domain", "K > 1, equal diagonal expectations g, zero off-diagonal reward-score moments."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise",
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
            id="training.estimator.group_gradient.audit_scale_compensated_bias",
            property="SCALE_COMPENSATED gives (K-2)g/(K-1).",
            conditions=(Condition("domain", "K > 1, equal diagonal expectations g, zero off-diagonal reward-score moments."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_zero_variance_group_no_signal",
        ),
        relation=Relation(
            id="training.estimator.group_gradient.audit_zero_variance_group_no_signal",
            property="Self-inclusive and LOO coefficients vanish.",
            conditions=(Condition("domain", "K > 1 and all realised rewards equal c."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
                "c": "common reward",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_zero_variance_groups_have_no_gradient_and_are_not_called_improvements",
            ),
        ),
    )
    def group_gradient(
        self,
        group: GroupRealisation,
        baseline_kind: BaselineKind | None,
        weighting: WeightingRule | None = None,
    ) -> tuple[Fraction, Fraction]:
        rewards = tuple(self.rewards.realised_reward(item) for item in group.rollouts)
        size = len(rewards)
        total = sum(rewards, Fraction(0))
        spec = (
            WeightedBaselineSpec.from_rule(group, weighting)
            if weighting is not None
            else None
        )
        gradient = Fraction(0)
        baseline_value = Fraction(0)
        for index, item in enumerate(group.rollouts):
            if spec is not None:
                baseline = spec.baseline(rewards)
            elif baseline_kind is BaselineKind.SELF_INCLUSIVE:
                baseline = total / size
            elif baseline_kind is BaselineKind.SCALE_COMPENSATED:
                baseline = Fraction(size, size - 1) * (total / size)
            elif baseline_kind is BaselineKind.LEAVE_ONE_OUT:
                baseline = (total - rewards[index]) / (size - 1)
            else:
                raise AuditDeclarationError("an estimator needs a baseline or a weighting rule")
            baseline_value += baseline / size
            gradient += (rewards[index] - baseline) * item.atom.log_prob_score
        return gradient / size, baseline_value


class PolicyGradientTarget:
    """The un-baselined policy-gradient target ``E[Σ_i R_i s_i / K]``."""

    def __init__(self, rewards: GroupRewardEvaluator) -> None:
        self.rewards = rewards

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_loo_unbiased",
        ),
        relation=Relation(
            id="training.estimator.evaluate.audit_loo_unbiased",
            property="Compute the reference g for the LOO arm.",
            conditions=(Condition("domain", "K > 1, equal diagonal expectations g, zero off-diagonal reward-score moments."),),
            mapping={
                "d": "product of policy atom laws",
                "X": "reward averaged over outcome and confidence",
                "D": "atom.log_prob_score",
                "g": "evaluate(policy)",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_policy_gradient_target_is_the_exact_expected_score_weighted_reward",
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise",
            ),
        ),
    )
    def evaluate(self, policy: FrozenRolloutPolicy) -> Fraction:
        return sum(
            (
                atom.weight * atom.log_prob_score * self.rewards.expected_reward(atom)
                for atom in policy.atoms
            ),
            Fraction(0),
        )


@dataclass(frozen=True)
class WeightedBaselineDiagnostics:
    """Exact diagnostics of the weighted-baseline unbiasedness condition.

    For a normalised baseline ``b = Σ_j w_j R_j / Σ_j w_j`` and the group-mean
    score ``D̄ = (1/K) Σ_i s_i``, the expected gradient is ``E[R D̄] - E[b D̄]``.
    Unbiasedness therefore holds exactly when ``E[b D̄] = 0``. Under frozen group
    independence this is equivalent to the cross condition
    ``Σ_j E[(w_j/W) R_j] · E[D̄ | w_{-j}] = 0`` plus ``E[D̄] = 0``; the code
    measures the condition exactly instead of asserting it. The residual
    variance of the subtracted term has the diagonal form
    ``Σ_j σ²(y_j) w_j² · D̄² / W²`` when ``E[D̄] = 0``.
    """

    conditional_cross_term: Fraction
    diagonal_variance: Fraction
    mean_score: Fraction
    cross_condition_holds: bool
    limiting_factor: str

    def as_dict(self) -> dict[str, object]:
        return {
            "E_baseline_times_mean_score": str(self.conditional_cross_term),
            "diagonal_variance": str(self.diagonal_variance),
            "mean_score": str(self.mean_score),
            "cross_condition_holds": self.cross_condition_holds,
            "limiting_factor": self.limiting_factor,
        }


class PolicyGradientComparator:
    """Runs every declared estimator arm on one shared frozen sample."""

    def __init__(self, group_size: int) -> None:
        if group_size < 2:
            raise AuditDeclarationError("group_size must be at least 2")
        self.group_size = group_size

    def compare(
        self,
        policy: FrozenRolloutPolicy,
        witness: JointWitness,
        reward: RewardSpec,
        weightings: tuple[tuple[str, WeightingRule], ...] = (),
        monte_carlo_replicates: int = 0,
        monte_carlo_seed: int = 20261216,
    ) -> EstimatorComparison:
        if policy.group_size != self.group_size:
            raise AuditDeclarationError(
                "comparator group_size must match the frozen policy group_size"
            )
        outcomes = OutcomeSampler(witness)
        rewards = GroupRewardEvaluator(outcomes, reward)
        expander = RolloutExpander(outcomes)
        sampler = FrozenGroupSampler(expander)
        estimator = GradientEstimator(rewards)
        target = PolicyGradientTarget(rewards).evaluate(policy)

        arms: list[ArmStatistics] = []
        sampled_variance: dict[BaselineKind, Fraction] = {}
        for kind in BaselineKind:
            arm = self._baseline_arm(kind, policy, sampler, estimator, target)
            sampled_variance[kind] = arm.gradient_variance
            arms.append(arm)
        for label, weighting in weightings:
            arms.append(
                self._weighted_arm(label, weighting, policy, rewards, sampler, estimator, target)
            )
        if policy.has_enumerable_confidence:
            for kind in (BaselineKind.SELF_INCLUSIVE, BaselineKind.LEAVE_ONE_OUT):
                arms.append(
                    self._baseline_arm(
                        kind,
                        policy,
                        sampler,
                        estimator,
                        target,
                        mode=ConfidenceMode.EXACT_EXPECTATION,
                        sampled_variance=sampled_variance[kind],
                    )
                )
        monte_carlo = self._monte_carlo(
            policy, sampler, estimator, target, arms, monte_carlo_replicates, monte_carlo_seed
        )
        return EstimatorComparison(
            target_gradient=target,
            arms=tuple(arms),
            monte_carlo=monte_carlo,
            verifier_calls=outcomes.verifier_calls,
        )

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_rao_blackwell_variance_drop",
        ),
        relation=Relation(
            id="training.estimator.baseline_arm.audit_rao_blackwell_variance_drop",
            property="Subtract conditional-mean variance from sampled gradient variance.",
            conditions=(Condition("domain", "Exact confidence integration computes the conditional mean for the selected baseline."),),
            mapping={
                "P": "sampled group law",
                "Y": "group before confidence draws",
                "G": "sampled gradient",
                "m": "conditional gradient mean",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_rao_blackwellisation_removes_a_measured_share_of_gradient_variance",
            ),
        ),
    )
    def _baseline_arm(
        self,
        kind: BaselineKind,
        policy: FrozenRolloutPolicy,
        sampler: FrozenGroupSampler,
        estimator: GradientEstimator,
        target: Fraction,
        mode: ConfidenceMode = ConfidenceMode.SAMPLED,
        sampled_variance: Fraction | None = None,
    ) -> ArmStatistics:
        groups = sampler.enumerate_groups(policy, mode)
        accumulator = GradientMomentAccumulator()
        for group in groups:
            gradient, _ = estimator.group_gradient(group, kind)
            accumulator.add(group.weight, gradient)
        arm_id = kind.value if mode is ConfidenceMode.SAMPLED else f"{kind.value}_exact_confidence"
        variance = accumulator.moment - accumulator.mean ** 2
        conditional = (
            Fraction(0) if sampled_variance is None else sampled_variance - variance
        )
        share = (
            None
            if sampled_variance in (None, Fraction(0))
            else conditional / sampled_variance
        )
        return ArmStatistics(
            arm_id=arm_id,
            baseline_label=kind.label_zh,
            confidence_mode=mode,
            expected_gradient=accumulator.mean,
            gradient_second_moment=accumulator.moment,
            target_gradient=target,
            bias=accumulator.mean - target,
            gradient_variance=variance,
            squared_signal_to_noise=accumulator.squared_signal_to_noise,
            evidence=ArmEvidence(
                is_zero_signal=accumulator.mean == 0,
                unbiasedness_status=(
                    "unbiased"
                    if kind is BaselineKind.LEAVE_ONE_OUT
                    else "biased_scale"
                    if kind is BaselineKind.SELF_INCLUSIVE
                    else "scale_mismatch"
                ),
                unbiasedness_detail=_BASELINE_DETAILS[kind],
                conditional_variance=conditional,
                conditional_variance_share=share,
                exact_enumerated_groups=accumulator.count,
            ),
        )

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.EstimatorComparison",
            theorem="Frontier.audit_weighted_baseline_unbiased_iff",
        ),
        relation=Relation(
            id="training.estimator.weighted_arm.audit_weighted_baseline_unbiased_iff",
            property="Measure the baseline-score cross moment controlling bias.",
            conditions=(Condition("domain", "Exchangeable finite group, K > 0, common diagonal g, W nonzero."),),
            mapping={
                "d": "frozen group law",
                "K": "group size",
                "X": "realised rewards",
                "D": "atom log_prob_score",
                "g": "baseline-free expected reward times score",
                "w": "per-rollout weights",
                "W": "sum of weights",
            },
            tests=(
                "tests/audit/test_estimator_comparison.py::TestEstimatorComparison::test_weighted_baselines_measure_their_unbiasedness_condition_exactly",
            ),
        ),
    )
    def _weighted_arm(
        self,
        label: str,
        weighting: WeightingRule,
        policy: FrozenRolloutPolicy,
        rewards: GroupRewardEvaluator,
        sampler: FrozenGroupSampler,
        estimator: GradientEstimator,
        target: Fraction,
    ) -> ArmStatistics:
        groups = sampler.enumerate_groups(policy, ConfidenceMode.SAMPLED)
        accumulator = GradientMomentAccumulator()
        cross = Fraction(0)
        diagonal = Fraction(0)
        variances = {
            segment.segment_id: rewards.reward_variance(policy, segment)
            for segment in {atom.segment for atom in policy.atoms}
        }
        for group in groups:
            gradient, _ = estimator.group_gradient(group, None, weighting)
            accumulator.add(group.weight, gradient)
            spec = WeightedBaselineSpec.from_rule(group, weighting)
            group_rewards = tuple(rewards.realised_reward(item) for item in group.rollouts)
            baseline_value = spec.baseline(group_rewards)
            mean_score = sum(
                (item.atom.log_prob_score for item in group.rollouts), Fraction(0)
            ) / len(group.rollouts)
            cross += group.weight * baseline_value * mean_score
            normaliser = sum(spec.weights, Fraction(0)) ** 2
            diagonal += (
                group.weight
                * sum(
                    (
                        weight ** 2 * variances[item.atom.segment.segment_id]
                        for weight, item in zip(spec.weights, group.rollouts)
                    ),
                    Fraction(0),
                )
                * mean_score ** 2
                / normaliser
            )
        mean = accumulator.mean
        mean_score_total = sum(
            (atom.weight * atom.log_prob_score for atom in policy.atoms), Fraction(0)
        )
        diagnostics = WeightedBaselineDiagnostics(
            conditional_cross_term=cross,
            diagonal_variance=diagonal,
            mean_score=mean_score_total,
            cross_condition_holds=cross == 0,
            limiting_factor=(
                "E[b·D̄] = 0 成立：加权 baseline 在此冻结策略点无偏。"
                if cross == 0
                else (
                    f"E[b·D̄] = {cross} ≠ 0：加权 baseline 在此冻结策略点有偏，"
                    "有限样本限制来自权重与本 rollout 奖励/score 的相关性；"
                    "不能以 LOO 的无偏定理为其背书。"
                )
            ),
        )
        return ArmStatistics(
            arm_id=f"weighted_{label}",
            baseline_label=f"加权 baseline（{label}）",
            confidence_mode=ConfidenceMode.SAMPLED,
            expected_gradient=mean,
            gradient_second_moment=accumulator.moment,
            target_gradient=target,
            bias=mean - target,
            gradient_variance=accumulator.moment - accumulator.mean ** 2,
            squared_signal_to_noise=accumulator.squared_signal_to_noise,
            evidence=ArmEvidence(
                is_zero_signal=mean == 0,
                unbiasedness_status="unbiased" if cross == 0 else "measured_bias",
                unbiasedness_detail=(
                    f"{weighting.description}；无偏条件 E[b·D̄]=0 由精确枚举核验，"
                    "权重依赖本 rollout 自身实现时一般不成立。"
                ),
                exact_enumerated_groups=accumulator.count,
                weighted_diagnostics=diagnostics,
            ),
        )

    def _monte_carlo(
        self,
        policy: FrozenRolloutPolicy,
        sampler: FrozenGroupSampler,
        estimator: GradientEstimator,
        target: Fraction,
        arms: list[ArmStatistics],
        replicates: int,
        seed: int,
    ) -> tuple[MonteCarloStatistics, ...]:
        if replicates <= 0:
            return ()
        results: list[MonteCarloStatistics] = []
        by_id = {arm.arm_id: arm for arm in arms}
        for kind in (BaselineKind.SELF_INCLUSIVE, BaselineKind.LEAVE_ONE_OUT):
            for mode in (ConfidenceMode.SAMPLED, ConfidenceMode.EXACT_EXPECTATION):
                arm_id = kind.value if mode is ConfidenceMode.SAMPLED else f"{kind.value}_exact_confidence"
                exact = by_id.get(arm_id)
                if exact is None:
                    continue
                outcome_draws = sampler.expander.outcomes.stochastic_outcome_draws
                groups = sampler.sample_groups(policy, mode, replicates, seed)
                leaves, cheaper = sampler.mc_feasibility(policy, mode)
                gradients = [
                    estimator.group_gradient(group, kind)[0] for group in groups
                ]
                mean = sum(gradients, Fraction(0)) / replicates
                spread = sum((g - mean) ** 2 for g in gradients) / replicates
                outcome_draws = (
                    sampler.expander.outcomes.stochastic_outcome_draws - outcome_draws
                )
                exact_confidence = mode is ConfidenceMode.EXACT_EXPECTATION
                results.append(
                    MonteCarloStatistics(
                        arm_id=arm_id,
                        replicates=replicates,
                        mean_gradient=mean,
                        variance_of_estimator=(
                            spread if exact_confidence else spread / replicates
                        ),
                        exact_gradient_variance=exact.gradient_variance,
                        conditional_variance=exact.conditional_variance,
                        conditional_variance_share=exact.conditional_variance_share,
                        rollout_draws=replicates * self.group_size,
                        stochastic_outcome_replicates=outcome_draws,
                        budget_note=(
                            f"固定采样预算口径：MC 每次重复抽取 K={self.group_size} 条 rollout，"
                            f"共 {replicates} 次重复。"
                            "采样置信度臂的估计量方差 Var(Ĝ)=单组梯度方差/replicates。"
                            "精确置信度臂在**同一单组 rollout 预算**下对该组所有置信度分支"
                            "取条件期望，报告的是 Rao–Blackwell 化后的单组梯度方差，"
                            "不除以 replicates；它与采样置信度 MC 估计量的方差口径不同，"
                            "不能直接宣称同一固定采样预算下获得了零方差或同比例增益。"
                            f"本行使用{'精确置信度单组方差' if exact_confidence else 'MC 估计量方差'}。"
                            f"本臂每条 rollout 的枚举叶子数为 {leaves}，"
                            f"MC 相对枚举更省的判据（叶子数 > K²）为 {cheaper}。"
                            f"随机 outcome 抽样次数为 {outcome_draws}；确定性 verifier 不重复调用。"
                            "各 MC 臂使用同一 seed 与同一采样顺序，不保证策略更新后"
                            "各臂观测到同一动作轨迹；置信度精确期望臂复用同一批 rollout，"
                            "只对置信度取条件期望。"
                        ),
                    )
                )
        return tuple(results)


_BASELINE_DETAILS = {
    BaselineKind.SELF_INCLUSIVE: (
        "self-inclusive 组均值把一阶项缩放为 (K-1)/K·g"
        "（Frontier.est_self_inclusive_baseline_scaling_at_piTheta）。"
    ),
    BaselineKind.SCALE_COMPENSATED: (
        "K/(K-1) 尺度补偿仅把自含基线替换为 K/(K-1)·R̄，"
        "一般一阶系数为 (K-2)/(K-1)·g，并不恢复无偏目标；"
        "K=2 时期望梯度为零（Frontier.audit_scale_compensated_bias）。"
    ),
    BaselineKind.LEAVE_ONE_OUT: (
        "leave-one-out 在组内独立、score 零均值条件下无偏"
        "（Frontier.est_loo_baseline_unbiased_at_piTheta）。"
    ),
}
