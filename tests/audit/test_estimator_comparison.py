"""Frozen-rollout policy-gradient estimator comparison (spec #125 / ticket #129).

Every expected rational below comes from the independent enumerations recorded
outside the repository (``derive_expected.py`` / ``derive_expected2.py``), which
share no code with ``cygnus.audit``. The K=2 frozen policy gives score +1 to
solve segment ``y1`` (c_det = 1) and -1 to ``y0`` (c_det = 0), on the confidence
grid {1/4, 3/4} with weights 3/8, 1/8, 1/8, 3/8.
"""

from __future__ import annotations

import unittest
from fractions import Fraction as F

from cygnus.audit.estimator import (
    BaselineKind,
    ConfidenceLaw,
    ConfidenceMode,
    ConfidenceWeighting,
    FrozenGroupSampler,
    FrozenRolloutPolicy,
    GradientEstimator,
    GroupRealisation,
    GroupRewardEvaluator,
    OutcomeSampler,
    PolicyGradientComparator,
    PolicyGradientTarget,
    RolloutAtom,
    RolloutExpander,
    RolloutRealisation,
    SegmentWeighting,
    UniformWeighting,
)
from cygnus.audit.evaluation import RewardShapeKind, RewardSpec
from cygnus.audit.model import (
    BernoulliOutcomeLaw,
    DeterministicScoring,
    DeterministicVerifier,
    EnvironmentKind,
    InformationState,
    JointAtom,
    JointDistribution,
    JointWitness,
    SolveSegment,
    StochasticLatentEnvironment,
)

PAPER = RewardSpec(RewardShapeKind.PAPER_CODE)


class EstimatorComparisonScenario:
    def det_witness(self, mapping: dict[str, int] | None = None) -> JointWitness:
        return JointWitness(
            witness_id="t4-det-verifier",
            information_state=InformationState(
                state_id="F_solve",
                sigma_algebra="sigma(solve_segment)",
                contains=("solve_segment",),
                excludes=("latent_correctness",),
            ),
            kind=EnvironmentKind.DETERMINISTIC_VERIFIER,
            distribution=JointDistribution(
                (
                    JointAtom(
                        SolveSegment("y1"), DeterministicScoring(F(1)), F(1)
                    ),
                )
            ),
            verifier=DeterministicVerifier(mapping or {"y1": 1, "y0": 0}),
        )

    def frozen_policy(self) -> FrozenRolloutPolicy:
        return FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(SolveSegment("y1"), F(1), F(3, 8), ConfidenceLaw.point(F(3, 4))),
                RolloutAtom(SolveSegment("y1"), F(1), F(1, 8), ConfidenceLaw.point(F(1, 4))),
                RolloutAtom(SolveSegment("y0"), F(-1), F(1, 8), ConfidenceLaw.point(F(1, 4))),
                RolloutAtom(SolveSegment("y0"), F(-1), F(3, 8), ConfidenceLaw.point(F(3, 4))),
            ),
        )

    def compare(self, policy=None, witness=None, **kwargs):
        return PolicyGradientComparator(group_size=2).compare(
            policy or self.frozen_policy(), witness or self.det_witness(), PAPER, **kwargs
        )


scenario = EstimatorComparisonScenario()


class TestEstimatorComparison(unittest.TestCase):

    def test_policy_gradient_target_is_the_exact_expected_score_weighted_reward(self):
        witness = scenario.det_witness()
        target = PolicyGradientTarget(GroupRewardEvaluator(OutcomeSampler(witness), PAPER)).evaluate(
            scenario.frozen_policy()
        )

        # Independent per-atom terms: (y1,q=3/4) 47/32, (y1,q=1/4) 39/32,
        # (y0,q=1/4) 31/32, (y0,q=3/4) 23/32, signed by the log-prob score.
        assert target == (
            F(3, 8) * F(47, 32) + F(1, 8) * F(39, 32)
            - F(1, 8) * F(31, 32) - F(3, 8) * F(23, 32)
        )
        assert target == F(5, 16)

    def test_three_baselines_report_exact_bias_second_moment_and_signal_to_noise(self):
        comparison = scenario.compare()

        arms = {arm.arm_id: arm for arm in comparison.arms}
        assert set(arms) == {"self_inclusive", "scale_compensated", "leave_one_out"}
        target = F(5, 16)
        self_inclusive = arms["self_inclusive"]
        assert self_inclusive.expected_gradient == F(5, 32)
        assert self_inclusive.bias == F(5, 32) - target
        assert self_inclusive.gradient_second_moment == F(53, 1024)
        assert self_inclusive.gradient_variance == F(7, 256)
        assert self_inclusive.squared_signal_to_noise == F(25, 28)

        loo = arms["leave_one_out"]
        assert loo.expected_gradient == target
        assert loo.bias == 0
        assert loo.gradient_second_moment == F(53, 256)
        assert loo.gradient_variance == F(7, 64)
        assert loo.squared_signal_to_noise == F(25, 28)
        assert loo.unbiasedness_status == "unbiased"

        scaled = arms["scale_compensated"]
        assert scaled.expected_gradient == 0
        assert scaled.bias == -target
        assert scaled.gradient_variance == F(1437, 2048)
        assert scaled.is_zero_signal
        assert not loo.is_zero_signal

    def test_scale_compensation_is_not_unbiased_and_never_wins_on_zero_signal(self):
        comparison = scenario.compare()
        scaled = comparison.arm("scale_compensated")
        loo = comparison.arm("leave_one_out")
        # Naive K/(K-1) rescaling of the baseline is a different estimator, not the
        # bias correction of the self-inclusive mean: it destroys the signal here.
        assert scaled.bias == -F(5, 16)
        assert scaled.gradient_variance > loo.gradient_variance
        assert scaled.unbiasedness_status == "scale_mismatch"

    def test_weighted_baselines_measure_their_unbiasedness_condition_exactly(self):
        comparison = scenario.compare(
            weightings=(
                ("uniform", UniformWeighting()),
                ("segment", SegmentWeighting({"y1": F(2), "y0": F(1)})),
                ("confidence", ConfidenceWeighting()),
            )
        )

        uniform = comparison.arm("weighted_uniform")
        # Uniform weights reproduce the self-inclusive mean exactly.
        assert uniform.expected_gradient == F(5, 32)
        assert uniform.gradient_variance == F(7, 256)
        assert uniform.weighted_diagnostics is not None
        assert uniform.weighted_diagnostics.conditional_cross_term == F(5, 32)
        assert uniform.weighted_diagnostics.mean_score == 0
        assert not uniform.weighted_diagnostics.cross_condition_holds

        segment = comparison.arm("weighted_segment")
        assert segment.expected_gradient == F(5, 32)
        assert segment.bias == -F(5, 32)
        assert segment.weighted_diagnostics.conditional_cross_term == F(5, 32)
        # Independently: E[D̄²] = 1/2 and σ²(y1)=σ²(y0)=3/128, so the diagonal
        # variance is 3/128 * (1/2) * E[(Σ w_j²)/(Σ w_j)²] = 3/1024.
        assert segment.weighted_diagnostics.diagonal_variance == F(3, 1024)
        assert uniform.weighted_diagnostics.diagonal_variance == F(3, 1024)

        confidence = comparison.arm("weighted_confidence")
        assert confidence.expected_gradient == F(39, 256)
        assert confidence.bias == -F(41, 256)
        assert confidence.gradient_variance == F(5629, 196608)
        assert confidence.weighted_diagnostics.conditional_cross_term == F(41, 256)
        # A lower SNR than the plain group mean: weighting buys nothing here.
        assert confidence.squared_signal_to_noise < uniform.squared_signal_to_noise

    def test_rao_blackwellisation_removes_a_measured_share_of_gradient_variance(self):
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(
                    SolveSegment("y1"), F(1), F(1, 2),
                    ConfidenceLaw(((F(3, 4), F(1, 2)), (F(1, 4), F(1, 2)))),
                ),
                RolloutAtom(
                    SolveSegment("y0"), F(-1), F(1, 2),
                    ConfidenceLaw(((F(3, 4), F(1, 2)), (F(1, 4), F(1, 2)))),
                ),
            ),
        )
        comparison = scenario.compare(policy=policy)

        sampled = comparison.arm("self_inclusive")
        exact = comparison.arm("self_inclusive_exact_confidence")
        assert sampled.expected_gradient == F(1, 8)
        assert sampled.gradient_variance == F(5, 256)
        assert exact.expected_gradient == sampled.expected_gradient
        assert exact.bias == sampled.bias
        assert exact.gradient_variance == F(1, 64)
        assert exact.conditional_variance == F(5, 256) - F(1, 64)
        assert exact.conditional_variance_share == (F(5, 256) - F(1, 64)) / F(5, 256)
        assert exact.conditional_variance_share == F(1, 5)
        # Rao–Blackwellisation cannot increase the gradient variance.
        assert exact.gradient_variance < sampled.gradient_variance
        assert exact.squared_signal_to_noise > sampled.squared_signal_to_noise

        loo_exact = comparison.arm("leave_one_out_exact_confidence")
        assert loo_exact.expected_gradient == F(1, 4)
        assert loo_exact.gradient_variance == F(1, 16)
        assert loo_exact.conditional_variance_share == F(1, 5)

    def test_constant_confidence_and_ties_keep_a_nonzero_signal(self):
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(SolveSegment("y1"), F(1), F(1, 2), ConfidenceLaw.point(F(1, 2))),
                RolloutAtom(SolveSegment("y0"), F(-1), F(1, 2), ConfidenceLaw.point(F(1, 2))),
            ),
        )
        comparison = scenario.compare(policy=policy)

        assert comparison.arm("self_inclusive").expected_gradient == F(1, 8)
        assert comparison.arm("self_inclusive").gradient_variance == F(1, 64)
        assert comparison.arm("leave_one_out").expected_gradient == F(1, 4)
        assert comparison.arm("leave_one_out").gradient_variance == F(1, 16)
        # Tied confidences still leave an answer-correctness signal.
        assert not comparison.arm("leave_one_out").is_zero_signal

    def test_zero_variance_groups_have_no_gradient_and_are_not_called_improvements(self):
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(SolveSegment("y1"), F(1), F(1), ConfidenceLaw.point(F(1, 2))),
            ),
        )
        comparison = scenario.compare(policy=policy)

        for arm_id in ("self_inclusive", "leave_one_out"):
            arm = comparison.arm(arm_id)
            assert arm.expected_gradient == 0
            assert arm.gradient_variance == 0
            assert arm.squared_signal_to_noise is None
            assert arm.is_zero_signal
        # The scale-compensated arm even moves a zero-signal group away from zero.
        assert comparison.arm("scale_compensated").expected_gradient == -F(11, 8)

    def test_deterministic_outcomes_are_not_resampled_and_verifier_runs_once_per_segment(self):
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(SolveSegment("y1"), F(1), F(1, 2), ConfidenceLaw.point(F(3, 4))),
                RolloutAtom(SolveSegment("y0"), F(-1), F(1, 2), ConfidenceLaw.point(F(1, 4))),
            ),
        )
        comparison = scenario.compare(policy=policy, monte_carlo_replicates=64)

        # Two solve segments only, even with 64 Monte Carlo replicates × K = 2.
        assert comparison.verifier_calls == 2
        for arm in comparison.arms:
            assert arm.gradient_variance >= 0
        assert comparison.arm("leave_one_out").gradient_variance > 0

    def test_monte_carlo_budget_is_reported_against_exact_enumeration(self):
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(
                    SolveSegment("y1"), F(1), F(1, 2),
                    ConfidenceLaw(((F(3, 4), F(1, 2)), (F(1, 4), F(1, 2)))),
                ),
                RolloutAtom(
                    SolveSegment("y0"), F(-1), F(1, 2),
                    ConfidenceLaw(((F(3, 4), F(1, 2)), (F(1, 4), F(1, 2)))),
                ),
            ),
        )
        comparison = scenario.compare(policy=policy, monte_carlo_replicates=256)

        rows = {row.arm_id: row for row in comparison.monte_carlo}
        assert set(rows) == {
            "self_inclusive", "leave_one_out",
            "self_inclusive_exact_confidence", "leave_one_out_exact_confidence",
        }
        for row in rows.values():
            assert row.replicates == 256
            assert "预算" in row.budget_note or "replicates" in row.budget_note
            # Sampled MC divides its single-group spread by replicates; exact
            # confidence keeps the RB single-group variance (asserted below).
            assert row.variance_of_estimator >= 0
            assert row.exact_gradient_variance > 0
            assert row.rollout_draws == 256 * 2
        exact_row = rows["self_inclusive_exact_confidence"]
        # Exact expectation is a single-group RB estimator. Replication averages
        # rollout draws, but never divides its single-group conditional variance.
        assert exact_row.variance_of_estimator == exact_row.exact_gradient_variance
        assert "不除以 replicates" in exact_row.budget_note
        assert exact_row.conditional_variance_share == F(1, 5)
        # Common random numbers: the two arms share the same replicate count and seed.
        assert rows["self_inclusive"].replicates == exact_row.replicates
        assert exact_row.stochastic_outcome_replicates == 0

    def test_stochastic_latent_environment_uses_explicit_repeated_outcomes(self):
        witness = JointWitness(
            witness_id="t4-stochastic",
            information_state=InformationState(
                state_id="F_solve",
                sigma_algebra="sigma(solve_segment)",
                contains=("solve_segment",),
                excludes=("latent_correctness",),
            ),
            kind=EnvironmentKind.STOCHASTIC_LATENT_CORRECTNESS,
            distribution=JointDistribution(
                (JointAtom(SolveSegment("y1"), DeterministicScoring(F(1)), F(1)),)
            ),
            latent_environment=StochasticLatentEnvironment(
                {
                    "y1": BernoulliOutcomeLaw(F(1, 2)),
                    "y0": BernoulliOutcomeLaw(F(1, 2)),
                }
            ),
        )
        policy = FrozenRolloutPolicy(
            group_size=2,
            atoms=(
                RolloutAtom(SolveSegment("y1"), F(1), F(1, 2), ConfidenceLaw.point(F(1, 2))),
                RolloutAtom(SolveSegment("y0"), F(-1), F(1, 2), ConfidenceLaw.point(F(1, 2))),
            ),
        )
        comparison = scenario.compare(
            policy=policy, witness=witness, monte_carlo_replicates=16, monte_carlo_seed=29
        )

        # No deterministic verifier exists in this environment; only stochastic
        # outcomes are explicitly redrawn in every MC rollout.
        assert all(row.stochastic_outcome_replicates > 0 for row in comparison.monte_carlo)
        assert comparison.verifier_calls == 0
        # p_cond(F_solve) = 1/2 makes the frozen target vanish: at q = 1/2 every
        # outcome-independent reward has zero expected score-weighted value, so the
        # audit reports an explicit zero-signal state instead of a phantom win.
        assert comparison.target_gradient == 0
        assert comparison.arm("leave_one_out").expected_gradient == 0
        assert comparison.arm("leave_one_out").is_zero_signal
        # Repeated outcome aggregation is exact here: each segment contributes two
        # Bernoulli branches, hence 4^2 = 16 enumerated groups instead of 2^2 = 4.
        assert comparison.arm("leave_one_out").exact_enumerated_groups == 16
        det = scenario.compare(policy=policy)
        assert det.arm("leave_one_out").exact_enumerated_groups == 4

    def test_common_random_numbers_share_one_frozen_group_between_arms(self):
        """Both arms evaluate the SAME frozen group realisation, not two samples."""
        policy = scenario.frozen_policy()
        witness = scenario.det_witness()
        outcomes = OutcomeSampler(witness)
        estimator = GradientEstimator(GroupRewardEvaluator(outcomes, PAPER))
        sampler = FrozenGroupSampler(RolloutExpander(outcomes))

        atoms = list(policy.atoms)
        group = GroupRealisation(
            rollouts=(
                RolloutRealisation(atom=atoms[0], outcome=1, confidence=F(3, 4), weight=F(3, 8)),
                RolloutRealisation(atom=atoms[3], outcome=0, confidence=F(3, 4), weight=F(3, 8)),
            ),
            weight=F(9, 64),
        )
        # Independent hand computation on this single group: R_a = 47/32, R_b = 23/32,
        # R̄ = 35/32, so (R_a - R̄) = 12/32 = 3/8 and (R_b - R̄) = -3/8.
        # self-inclusive: (1/2)[(3/8)·1 + (-3/8)·(-1)] = 3/8.
        si, _ = estimator.group_gradient(group, BaselineKind.SELF_INCLUSIVE)
        loo, _ = estimator.group_gradient(group, BaselineKind.LEAVE_ONE_OUT)
        scaled, _ = estimator.group_gradient(group, BaselineKind.SCALE_COMPENSATED)
        assert si == F(3, 8)
        # LOO at K = 2 uses the peer reward as baseline: (1/2)[(R_a-R_b) + (R_b-R_a)(-1)]
        #   = R_a - R_b = 24/32 = 3/4.
        assert loo == F(3, 4)
        # scale compensation at K = 2: b = 2·R̄ = 35/16, so the centred terms are
        # R_a - b = -23/32 and R_b - b = -47/32; averaging with scores +1/-1 gives
        # (1/2)(-23/32 + 47/32) = 12/32 = 3/8 — identical to self-inclusive whenever
        # both scores have the same magnitude, which is why it is not a debiasing.
        assert scaled == F(3, 8)

        sampled = sampler.sample_groups(policy, ConfidenceMode.SAMPLED, 8, seed=11)
        exact = sampler.sample_groups(policy, ConfidenceMode.EXACT_EXPECTATION, 8, seed=11)
        assert len(sampled) == len(exact) == 8
        for left, right in zip(sampled, exact):
            # Same seed, same rollout identities and outcomes; only confidence differs.
            assert [r.atom.segment.segment_id for r in left.rollouts] == [
                r.atom.segment.segment_id for r in right.rollouts
            ]
            assert [r.outcome for r in left.rollouts] == [r.outcome for r in right.rollouts]
            assert all(r.confidence is None for r in right.rollouts)
