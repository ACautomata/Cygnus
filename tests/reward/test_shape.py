import pytest

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import BatchResult, RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RewardConfig,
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
from cygnus.reward.shape import PaperRewardShape, RewardShapeSelector

FORMULA = RewardFormula()


class PaperShapeCases:
    """Builds the paper shape used by the reward-shape tests."""

    def with_brier_weight(self, brier_coefficient: float = 0.5) -> PaperRewardShape:
        return PaperRewardShape(brier_coefficient, FORMULA)


@pytest.fixture
def paper_shape_cases() -> PaperShapeCases:
    return PaperShapeCases()


def test_paper_shape_rewards_the_four_corners(paper_shape_cases):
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


def test_paper_shape_at_mid_confidence(paper_shape_cases):
    shape = paper_shape_cases.with_brier_weight()

    correct = shape.compose(True, 1, 0.8)
    wrong = shape.compose(True, 0, 0.8)

    assert correct.brier_term == pytest.approx(0.96)
    assert correct.reward == pytest.approx(1.48)
    assert wrong.brier_term == pytest.approx(0.36)
    assert wrong.reward == pytest.approx(0.68)


def test_paper_shape_reports_no_shape_term_and_no_gate(paper_shape_cases):
    shape = paper_shape_cases.with_brier_weight()

    composition = shape.compose(True, 1, 0.8)

    assert composition.shape_term is None
    assert composition.gate is None


def test_zero_brier_weight_falls_back_to_the_outcome_only(paper_shape_cases):
    shape = paper_shape_cases.with_brier_weight(0.0)

    correct = shape.compose(True, 1, 0.4)
    wrong = shape.compose(True, 0, 0.4)

    assert correct.reward == pytest.approx(1.0)
    assert wrong.reward == pytest.approx(0.5)
    assert correct.brier_term == 0.0
    assert wrong.brier_term == 0.0
    assert correct.shape_term is None
    assert wrong.gate is None


def test_format_failure_zeroes_the_reward_and_the_brier_term(paper_shape_cases):
    shape = paper_shape_cases.with_brier_weight()

    composition = shape.compose(False, 1, 1.0)

    assert composition.reward == 0.0
    assert composition.brier_term == 0.0
    assert composition.shape_term is None
    assert composition.gate is None


def test_selector_builds_the_paper_shape_with_the_config_weight():
    selector = RewardShapeSelector()

    shape = selector.select(RewardConfig(ConfidenceSource.SCORING_SEGMENT), FORMULA)

    assert isinstance(shape, PaperRewardShape)
    assert shape.compose(True, 1, 0.8).reward == pytest.approx(1.48)


def test_selector_without_a_confidence_source_has_no_brier_weight():
    selector = RewardShapeSelector()

    shape = selector.select(RewardConfig(ConfidenceSource.NONE), FORMULA)

    assert shape.compose(True, 1, None).reward == pytest.approx(1.0)
    assert shape.compose(True, 0, None).reward == pytest.approx(0.5)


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


@pytest.fixture
def shape_rollouts() -> ShapeRollouts:
    return ShapeRollouts()


@pytest.fixture
def shape_entry_harness() -> ShapeRewardEntryHarness:
    return ShapeRewardEntryHarness()


def test_entry_reward_matches_the_paper_formula_through_the_shape(
    shape_rollouts, shape_entry_harness
):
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


def test_entry_without_a_confidence_source_rewards_correct_and_wrong(
    shape_rollouts, shape_entry_harness
):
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


def test_entry_format_failure_is_still_zero(
    shape_rollouts, shape_entry_harness
):
    scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

    result = shape_entry_harness.score(
        [shape_rollouts.make(solve_segment="<answer>7</answer>")],
        scorer,
        RewardConfig(ConfidenceSource.SCORING_SEGMENT),
    )

    entry = result.entries[0]
    assert entry.reward == 0.0
    assert entry.diagnostic.brier_term == 0.0
