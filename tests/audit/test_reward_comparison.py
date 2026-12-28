"""Public reward-model seam for the T3 frozen joint-distribution comparison."""

from fractions import Fraction
from pathlib import Path

import pytest

from cygnus.audit.model import AuditDeclarationError
from cygnus.audit.reward_comparison import (
    FrozenRewardEvaluator,
    RealInterval,
    ReportingLevel,
    RewardCandidateCatalog,
)
from cygnus.adapters.joint_policy import JointPolicyDocumentReader
import unittest


class TestRewardComparison(unittest.TestCase):
    def test_paper_candidate_reproduces_known_conditional_optimum_and_boundaries(self):
        paper = RewardCandidateCatalog().paper()

        assert paper.optimal_confidence(Fraction(1, 3), (Fraction(0), Fraction(1, 3), Fraction(1))) == Fraction(1, 3)
        assert paper.expected_reward(Fraction(1, 3), Fraction(1, 3)) == Fraction(19, 18)
        assert paper.reward(1, Fraction(0)) == 1
        assert paper.reward(0, Fraction(0)) == 1
        assert paper.reward(1, Fraction(1)) == Fraction(3, 2)
        assert paper.reward(0, Fraction(1)) == Fraction(1, 2)
        assert paper.gradient(1, Fraction(0)) == 1
        assert paper.gradient(0, Fraction(1)) == -1

    def test_log_and_spherical_are_checked_for_low_rate_reversal_and_boundaries(self):
        catalog = RewardCandidateCatalog()
        logarithmic = catalog.logarithmic()
        spherical = catalog.spherical()

        assert logarithmic.expected_reward(Fraction(0), Fraction(0)) == RealInterval.exact(Fraction(1))
        assert logarithmic.expected_reward(Fraction(1, 2), Fraction(1, 2)).upper < 1
        assert logarithmic.reward(0, Fraction(1)).lower is None
        assert logarithmic.gradient(1, Fraction(0)).upper is None

        # At p=1/2 the exact spherical value is 5/4 + sqrt(2)/4.
        value = spherical.expected_reward(Fraction(1, 2), Fraction(1, 2))
        assert Fraction(160355, 100000) < value.lower
        assert value.upper < Fraction(160356, 100000)
        assert spherical.expected_reward(Fraction(0), Fraction(0)) == Fraction(3, 2)
        assert spherical.reward(1, Fraction(0)) == Fraction(3, 2)
        assert spherical.gradient(1, Fraction(0)) == Fraction(1, 2)

    def test_extra_brier_weight_has_a_real_low_rate_penalty(self):
        heavy = RewardCandidateCatalog().brier(Fraction(1))

        assert heavy.expected_reward(Fraction(0), Fraction(0)) == 1
        assert heavy.expected_reward(Fraction(1, 4), Fraction(1, 4)) == Fraction(15, 16)

    def test_same_t2_frozen_law_preserves_brier_and_spherical_inversions(self):
        source = Path(__file__).parents[2] / "examples/audit/joint-policy-stochastic-inversion.json"
        environment = JointPolicyDocumentReader().read(source).environment
        evaluator = FrozenRewardEvaluator()
        catalog = RewardCandidateCatalog()

        paper_reward, paper_accuracy = evaluator.joint_optima(
            catalog.paper(), environment
        )
        spherical_reward, spherical_accuracy = evaluator.joint_optima(
            catalog.spherical(), environment
        )
        assert paper_reward.solve_segment == "a"
        assert paper_reward.accuracy == Fraction(2, 5)
        assert paper_accuracy.solve_segment == "b"
        assert paper_accuracy.accuracy == Fraction(1, 2)
        assert spherical_reward.solve_segment == "a"
        assert spherical_accuracy.solve_segment == "b"
        assert spherical_reward.accuracy < spherical_accuracy.accuracy

    def test_bimodal_is_a_decisive_reference_not_a_proper_candidate(self):
        bimodal = RewardCandidateCatalog().bimodal(Fraction(1, 5))

        assert bimodal.confidence_type == "decisive"
        assert not bimodal.proper
        assert bimodal.reward(1, Fraction(0)) == Fraction(7, 10)
        assert bimodal.reward(0, Fraction(0)) == Fraction(13, 10)
        assert bimodal.reward(1, Fraction(1)) == Fraction(3, 2)
        assert bimodal.reward(0, Fraction(1)) == Fraction(1, 20)
        assert bimodal.optimal_confidence(Fraction(1, 2), (Fraction(0), Fraction(1, 2), Fraction(1))) == 0
        assert bimodal.optimal_confidence(Fraction(3, 4), (Fraction(0), Fraction(1, 2), Fraction(1))) == 1

    def test_spherical_survives_t2_but_has_an_independent_accuracy_inversion(self):
        source = Path(__file__).parents[2] / "examples/audit/reward-spherical-inversion.json"
        environment = JointPolicyDocumentReader().read(source).environment
        catalog = RewardCandidateCatalog()
        spherical = catalog.spherical()

        first = FrozenRewardEvaluator().joint_optima(spherical, JointPolicyDocumentReader().read(
            Path(__file__).parents[2] / "examples/audit/joint-policy-stochastic-inversion.json").environment)
        second = FrozenRewardEvaluator().joint_optima(spherical, environment)

        assert first[0].solve_segment == "a"
        assert first[0].accuracy == Fraction(2, 5)
        assert second[0].solve_segment == "a"
        assert second[0].accuracy == Fraction(7, 20)
        assert second[1].accuracy == Fraction(2, 5)
        assert second[0].accuracy < second[1].accuracy

    def test_extra_brier_weight_changes_joint_ranking_instead_of_fixing_it(self):
        source = Path(__file__).parents[2] / "examples/audit/reward-brier-weight-inversion.json"
        environment = JointPolicyDocumentReader().read(source).environment
        paper, heavy = (
            FrozenRewardEvaluator().joint_optima(candidate, environment)
            for candidate in (RewardCandidateCatalog().paper(), RewardCandidateCatalog().brier(Fraction(1)))
        )

        assert paper[0].solve_segment == "b"
        assert heavy[0].solve_segment == "a"
        assert heavy[0].accuracy < heavy[1].accuracy

    def test_marginal_information_may_not_imply_conditional_calibration(self):
        source = Path(__file__).parents[2] / "examples/audit/joint-policy-det-counterexample.json"
        environment = JointPolicyDocumentReader().read(source).environment
        paper = RewardCandidateCatalog().paper()
        evaluator = FrozenRewardEvaluator()

        conditional = evaluator.report_at_level(
            paper, environment, ReportingLevel.REPORTING
        )
        marginal = evaluator.report_at_level(paper, environment, ReportingLevel.ANSWER)

        assert conditional.expected_brier_risk == 0
        assert marginal.expected_brier_risk == Fraction(1, 4)
        assert conditional.expected_reward.lower > marginal.expected_reward.upper

    def test_paired_frozen_rows_and_low_rate_degeneracy_are_explicit(self):
        source = Path(__file__).parents[2] / "examples/audit/reward-brier-weight-inversion.json"
        environment = JointPolicyDocumentReader().read(source).environment
        paper = RewardCandidateCatalog().paper()
        heavy = RewardCandidateCatalog().brier(Fraction(1))
        evaluator = FrozenRewardEvaluator()

        paired = evaluator.paired_rewards(paper, heavy, environment)
        low = evaluator.low_rate_scan(paper, heavy)

        assert all(row["outcome"] == paired[index]["outcome"] for index, row in enumerate(paired))
        assert any(row["advantage_delta"] != 0 for row in paired)
        assert any(row["strict_accuracy_reversal"] for row in low)
        assert not any(row["negative_wrong_low_confidence_reward"] for row in low)
        assert heavy.reward(0, Fraction(0)) == 1
        assert RewardCandidateCatalog().brier(Fraction(3)).reward(0, Fraction(0)) == 1

    def test_exact_fraction_path_never_leaks_float_and_infinity_signs_are_explicit(self):
        catalog = RewardCandidateCatalog()
        logarithmic = catalog.logarithmic()

        for rate, confidence in ((Fraction(2, 5), Fraction(1, 3)), (Fraction(2, 5), Fraction(1, 10))):
            value = logarithmic.expected_reward(rate, confidence)
            assert isinstance(value.lower, Fraction)
            assert isinstance(value.upper, Fraction)
            assert value.lower <= value.upper

        assert logarithmic.reward(0, Fraction(1)).serialize() == "-infinity"
        assert logarithmic.gradient(1, Fraction(0)).serialize() == "+infinity"
        assert logarithmic.gradient(0, Fraction(1)).serialize() == "-infinity"
        assert logarithmic.gradient(1, Fraction(1)) == RealInterval.exact(Fraction(1, 2))
        assert logarithmic.gradient(0, Fraction(0)) == RealInterval.exact(Fraction(-1, 2))

        # Integer callers are normalized to Fraction, never Python float.
        assert isinstance(catalog.brier(Fraction(1)).expected_reward(1, 0), Fraction)
        assert isinstance(catalog.spherical().expected_reward(0, 0), Fraction)
        assert catalog.bimodal(Fraction(1, 5)).expected_reward(1, 0) == Fraction(7, 10)

        with pytest.raises(AuditDeclarationError):
            RealInterval(0.5, 0.6)

    def test_spherical_boundaries_and_gradients_match_the_closed_form(self):
        spherical = RewardCandidateCatalog().spherical()

        assert spherical.reward(1, Fraction(1)) == 2
        assert spherical.reward(0, Fraction(1)) == 1
        assert spherical.reward(1, Fraction(0)) == Fraction(3, 2)
        assert spherical.reward(0, Fraction(0)) == Fraction(3, 2)
        assert spherical.gradient(1, Fraction(0)) == Fraction(1, 2)
        assert spherical.gradient(0, Fraction(0)) == 0
        assert spherical.gradient(1, Fraction(1)) == 0
        assert spherical.gradient(0, Fraction(1)) == Fraction(-1, 2)
        assert spherical.optimal_confidence(Fraction(1, 2), (Fraction(0), Fraction(1, 2), Fraction(1))) == Fraction(1, 2)

    def test_bimodal_gradient_is_not_artificially_zero_at_the_confidence_endpoints(self):
        bimodal = RewardCandidateCatalog().bimodal(Fraction(1, 5))

        low = bimodal.gradient(1, Fraction(0))
        high = bimodal.gradient(1, Fraction(1))
        assert isinstance(low, RealInterval) and low.lower > 0
        assert isinstance(high, RealInterval) and high.lower > 0

    def test_report_at_level_rejects_primitive_string_and_accepts_enum(self):
        source = Path(__file__).parents[2] / "examples/audit/joint-policy-det-counterexample.json"
        environment = JointPolicyDocumentReader().read(source).environment
        evaluator = FrozenRewardEvaluator()
        paper = RewardCandidateCatalog().paper()
        with pytest.raises(AuditDeclarationError):
            evaluator.report_at_level(paper, environment, "reporting")  # type: ignore[arg-type]
        assert evaluator.report_at_level(
            paper, environment, ReportingLevel.REPORTING
        ).solve_segment == "reporting"
