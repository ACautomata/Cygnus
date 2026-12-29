import pytest
from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import BatchResult, RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RewardConfig,
    RewardShapeKind,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
)
from cygnus.reward.scorer import Scorer
from tests.reward.fakes import FakeScorer
from cygnus.reward.rules import RewardFormula
from cygnus.reward.shape import (
    BIMODAL_CORRECT_PREMIUM,
    BIMODAL_DECISION_THRESHOLD,
    BIMODAL_HARM_ZONE_BOUNDARY,
    BIMODAL_PREMIUM_ZERO_GATE,
    BIMODAL_WRONG_PENALTY,
    BimodalCorners,
    BimodalRewardShape,
    ConfidenceGate,
    PaperRewardShape,
    RewardShapeSelector,
)
import unittest


FORMULA = RewardFormula()


class PaperShapeCases:
    """Builds the paper shape used by the reward-shape tests."""

    def with_brier_weight(self, brier_coefficient: float = 0.5) -> PaperRewardShape:
        return PaperRewardShape(brier_coefficient, FORMULA)


class ShapeRollouts:
    """Builds the rollout records used by the reward-entry seam tests."""

    def make(
        self,
        rollout_id: str = "r1",
        group_id: str = "g1",
        solve_segment: str = "<think>3 + 4 = 7</think>\n<answer>7</answer>",
        gold_answer: str = "7",
    ) -> RolloutRecord:
        return RolloutRecord(
            rollout_id=rollout_id,
            group_id=group_id,
            question="What is 3 + 4?",
            solve_segment=solve_segment,
            gold_answer=gold_answer,
        )


class ShapeRewardEntryHarness:
    """Scores rollouts through the reward entry, its highest seam."""

    def score(
        self,
        records: list[RolloutRecord],
        scorer: Scorer,
        config: RewardConfig,
    ) -> BatchResult:
        confidence_parser = ConfidenceParser()
        reward_entry = RewardEntry(
            scorer=scorer,
            config=config,
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )
        return reward_entry.score_batch(records)


class BimodalShapeCases:
    """Builds the bimodal shape and its gate for the spec #89 tests."""

    def gate(self, tau: float = 0.2) -> ConfidenceGate:
        return ConfidenceGate(tau=tau)

    def shape(self, tau: float = 0.2) -> BimodalRewardShape:
        return BimodalRewardShape(BimodalCorners(), self.gate(tau), FORMULA)


class TestRewardShape(unittest.TestCase):
    def test_paper_shape_rewards_the_four_corners(self):
        paper_shape_cases = PaperShapeCases()
        shape = paper_shape_cases.with_brier_weight()

        correct_sure = shape.compose(True, 1, 1.0)
        correct_unsure = shape.compose(True, 1, 0.0)
        wrong_unsure = shape.compose(True, 0, 0.0)
        wrong_sure = shape.compose(True, 0, 1.0)

        assert correct_sure.reward == pytest.approx(1.5)
        assert correct_unsure.reward == pytest.approx(1.0)
        assert wrong_unsure.reward == pytest.approx(1.0)
        assert wrong_sure.reward == pytest.approx(0.5)
        assert correct_sure.brier_term == pytest.approx(1.0)
        assert correct_unsure.brier_term == pytest.approx(0.0)
        assert wrong_unsure.brier_term == pytest.approx(1.0)
        assert wrong_sure.brier_term == pytest.approx(0.0)

    def test_paper_shape_at_mid_confidence(self):
        paper_shape_cases = PaperShapeCases()
        shape = paper_shape_cases.with_brier_weight()

        correct = shape.compose(True, 1, 0.8)
        wrong = shape.compose(True, 0, 0.8)

        assert correct.brier_term == pytest.approx(0.96)
        assert correct.reward == pytest.approx(1.48)
        assert wrong.brier_term == pytest.approx(0.36)
        assert wrong.reward == pytest.approx(0.68)

    def test_paper_shape_reports_no_shape_term_and_no_gate(self):
        paper_shape_cases = PaperShapeCases()
        shape = paper_shape_cases.with_brier_weight()

        composition = shape.compose(True, 1, 0.8)

        assert composition.shape_term is None
        assert composition.gate is None

    def test_zero_brier_weight_falls_back_to_the_outcome_only(self):
        paper_shape_cases = PaperShapeCases()
        shape = paper_shape_cases.with_brier_weight(0.0)

        correct = shape.compose(True, 1, 0.4)
        wrong = shape.compose(True, 0, 0.4)

        assert correct.reward == pytest.approx(1.0)
        assert wrong.reward == pytest.approx(0.5)
        assert correct.brier_term == 0.0
        assert wrong.brier_term == 0.0
        assert correct.shape_term is None
        assert wrong.gate is None

    def test_format_failure_zeroes_the_reward_and_the_brier_term(self):
        paper_shape_cases = PaperShapeCases()
        shape = paper_shape_cases.with_brier_weight()

        composition = shape.compose(False, 1, 1.0)

        assert composition.reward == 0.0
        assert composition.brier_term == 0.0
        assert composition.shape_term is None
        assert composition.gate is None

    def test_selector_builds_the_paper_shape_with_the_config_weight(self):
        selector = RewardShapeSelector()

        shape = selector.select(RewardConfig(ConfidenceSource.SCORING_SEGMENT), FORMULA)

        assert isinstance(shape, PaperRewardShape)
        assert shape.compose(True, 1, 0.8).reward == pytest.approx(1.48)

    def test_selector_without_a_confidence_source_has_no_brier_weight(self):
        selector = RewardShapeSelector()

        shape = selector.select(RewardConfig(ConfidenceSource.NONE), FORMULA)

        assert shape.compose(True, 1, None).reward == pytest.approx(1.0)
        assert shape.compose(True, 0, None).reward == pytest.approx(0.5)

    def test_entry_reward_matches_the_paper_formula_through_the_shape(self):
        shape_rollouts = ShapeRollouts()
        shape_entry_harness = ShapeRewardEntryHarness()
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

        result = shape_entry_harness.score(
            [shape_rollouts.make()],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.reward == pytest.approx(1.48)
        assert entry.diagnostic.brier_term == pytest.approx(0.96)
        assert entry.diagnostic.parse_status is ParseStatus.SUCCESS

    def test_entry_without_a_confidence_source_rewards_correct_and_wrong(self):
        shape_rollouts = ShapeRollouts()
        shape_entry_harness = ShapeRewardEntryHarness()
        correct = shape_rollouts.make("r1")
        wrong = shape_rollouts.make(
            "r2",
            solve_segment="<think>3 + 4 = 8</think>\n<answer>8</answer>",
        )

        result = shape_entry_harness.score(
            [correct, wrong],
            FakeScorer(),
            RewardConfig(ConfidenceSource.NONE),
        )

        assert [entry.reward for entry in result.entries] == pytest.approx([1.0, 0.5])
        assert [entry.diagnostic.brier_term for entry in result.entries] == [0.0, 0.0]

    def test_entry_format_failure_is_still_zero(self):
        shape_rollouts = ShapeRollouts()
        shape_entry_harness = ShapeRewardEntryHarness()
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

        result = shape_entry_harness.score(
            [shape_rollouts.make(solve_segment="<answer>7</answer>")],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.reward == 0.0
        assert entry.diagnostic.brier_term == 0.0

    def test_confidence_gate_pins_both_endpoints_exactly_to_zero_and_one(self):
        gate = ConfidenceGate()

        assert gate.evaluate(0.0) == 0.0
        assert gate.evaluate(1.0) == 1.0

    def test_confidence_gate_is_strictly_increasing_on_a_fixed_grid(self):
        gate = ConfidenceGate()
        values = [gate.evaluate(index / 100.0) for index in range(101)]

        assert all(later > earlier for earlier, later in zip(values, values[1:]))

    def test_confidence_gate_crosses_exactly_one_half_at_its_midpoint(self):
        gate = ConfidenceGate()

        assert gate.evaluate(0.5) == pytest.approx(0.5)

    def test_confidence_gate_rejects_a_non_positive_tau(self):
        with pytest.raises(ValueError):
            ConfidenceGate(tau=0.0)
        with pytest.raises(ValueError):
            ConfidenceGate(tau=-0.2)

    def test_bimodal_corners_take_the_four_values_in_strict_descending_order(self):
        corners = BimodalCorners()

        assert corners.correct_peak == 1.5
        assert corners.self_aware_peak == 1.3
        assert corners.underestimation_trough == 0.7
        assert corners.overconfidence_trough == 0.05
        assert (
            corners.correct_peak
            > corners.self_aware_peak
            > corners.underestimation_trough
            > corners.overconfidence_trough
        )
        assert corners.correct_premium == pytest.approx(0.8)
        assert corners.wrong_penalty == pytest.approx(1.25)

    def test_bimodal_corners_reject_a_non_descending_order(self):
        with pytest.raises(ValueError):
            BimodalCorners(
                correct_peak=1.3,
                self_aware_peak=1.3,
                underestimation_trough=0.7,
                overconfidence_trough=0.05,
            )

    def test_derived_constants_are_pinned_to_the_corner_geometry(self):
        assert BIMODAL_CORRECT_PREMIUM == pytest.approx(0.8)
        assert BIMODAL_WRONG_PENALTY == pytest.approx(1.25)
        assert BIMODAL_DECISION_THRESHOLD == pytest.approx(0.6098, abs=1e-4)
        assert BIMODAL_PREMIUM_ZERO_GATE == pytest.approx(0.2927, abs=1e-4)
        assert BIMODAL_HARM_ZONE_BOUNDARY == pytest.approx(0.353, abs=1e-3)
        assert BIMODAL_DECISION_THRESHOLD + BIMODAL_PREMIUM_ZERO_GATE == pytest.approx(
            0.9024, abs=1e-4
        )

    def test_harm_zone_boundary_is_where_the_gate_reaches_the_premium_zero(self):
        bimodal_shape_cases = BimodalShapeCases()
        shape = bimodal_shape_cases.shape()
        boundary = BIMODAL_HARM_ZONE_BOUNDARY

        assert shape.gate.evaluate(boundary) == pytest.approx(
            BIMODAL_PREMIUM_ZERO_GATE, abs=1e-9
        )
        below = boundary - 0.01
        above = boundary + 0.01
        assert shape.compose(True, 0, below).reward > shape.compose(True, 1, below).reward
        assert shape.compose(True, 0, above).reward < shape.compose(True, 1, above).reward

    def test_bimodal_shape_takes_the_exact_corner_values(self):
        bimodal_shape_cases = BimodalShapeCases()
        shape = bimodal_shape_cases.shape()

        assert shape.compose(True, 1, 1.0).reward == 1.5
        assert shape.compose(True, 0, 0.0).reward == 1.3
        assert shape.compose(True, 1, 0.0).reward == 0.7
        assert shape.compose(True, 0, 1.0).reward == 0.05

    def test_correct_branch_strictly_increases_and_wrong_branch_strictly_decreases(self):
        bimodal_shape_cases = BimodalShapeCases()
        shape = bimodal_shape_cases.shape()
        grid = [index / 100.0 for index in range(101)]
        correct = [shape.compose(True, 1, value).reward for value in grid]
        wrong = [shape.compose(True, 0, value).reward for value in grid]

        assert all(later > earlier for earlier, later in zip(correct, correct[1:]))
        assert all(later < earlier for earlier, later in zip(wrong, wrong[1:]))

    def test_paper_shape_ties_low_confidence_correct_and_wrong_while_bimodal_separates_them(self):
        paper_shape_cases = PaperShapeCases()
        bimodal_shape_cases = BimodalShapeCases()
        paper = paper_shape_cases.with_brier_weight()
        bimodal = bimodal_shape_cases.shape()

        assert paper.compose(True, 1, 0.0).reward == 1.0
        assert paper.compose(True, 0, 0.0).reward == 1.0
        assert bimodal.compose(True, 1, 0.0).reward == 0.7
        assert bimodal.compose(True, 0, 0.0).reward == 1.3

    def test_bimodal_shape_reports_the_gate_and_the_shape_term_against_the_paper_shape(self):
        bimodal_shape_cases = BimodalShapeCases()
        shape = bimodal_shape_cases.shape()

        correct = shape.compose(True, 1, 0.8)
        assert correct.gate == pytest.approx(0.874373, abs=1e-6)
        assert correct.brier_term == pytest.approx(0.96)
        assert correct.reward == pytest.approx(1.399498, abs=1e-6)
        assert correct.shape_term == pytest.approx(-0.080502, abs=1e-6)

        wrong = shape.compose(True, 0, 0.8)
        assert wrong.gate == pytest.approx(0.874373, abs=1e-6)
        assert wrong.brier_term == pytest.approx(0.36)
        assert wrong.reward == pytest.approx(0.207034, abs=1e-6)
        assert wrong.shape_term == pytest.approx(-0.472966, abs=1e-6)

    def test_bimodal_shape_shape_term_is_zero_at_the_correct_peak(self):
        bimodal_shape_cases = BimodalShapeCases()
        composition = bimodal_shape_cases.shape().compose(True, 1, 1.0)

        assert composition.shape_term == pytest.approx(0.0)

    def test_bimodal_shape_refuses_a_missing_confidence(self):
        bimodal_shape_cases = BimodalShapeCases()
        with pytest.raises(ValueError):
            bimodal_shape_cases.shape().compose(True, 1, None)

    def test_bimodal_shape_zeroes_every_term_on_format_failure(self):
        bimodal_shape_cases = BimodalShapeCases()
        composition = bimodal_shape_cases.shape().compose(False, 1, 0.9)

        assert composition.reward == 0.0
        assert composition.brier_term == 0.0
        assert composition.shape_term == 0.0
        assert composition.gate is None

    def test_shapes_expose_their_configured_names(self):
        paper_shape_cases = PaperShapeCases()
        bimodal_shape_cases = BimodalShapeCases()
        assert paper_shape_cases.with_brier_weight().name == "paper"
        assert bimodal_shape_cases.shape().name == "bimodal"

    def test_selector_builds_the_bimodal_shape_with_the_configured_tau(self):
        config = RewardConfig(
            ConfidenceSource.SCORING_SEGMENT,
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=0.3,
        )

        shape = RewardShapeSelector().select(config, FORMULA)

        assert isinstance(shape, BimodalRewardShape)
        assert shape.name == "bimodal"
        assert shape.compose(True, 1, 0.8).gate == pytest.approx(0.838666, abs=1e-6)
