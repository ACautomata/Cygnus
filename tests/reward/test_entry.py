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
    RewardFormula,
)
from cygnus.reward.scorer import Scorer
from tests.reward.fakes import FakeScorer
import unittest


class ExampleRollouts:
    """Builds the rollout records used by the reward-entry tests."""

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


class RewardEntryHarness:
    """Builds the reward use case with its real collaborators for behavior tests."""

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


class TestRewardEntry(unittest.TestCase):

    def test_config_derives_format_and_brier_weight_from_the_source(self):
        assert RewardConfig("none").confidence_source is ConfidenceSource.NONE
        assert RewardConfig("none").format_variant == "ta"
        assert RewardConfig("none").brier_coefficient == 0.0
        assert RewardConfig("rollout_tag").format_variant == "tabc"
        assert RewardConfig("rollout_tag").brier_coefficient == 0.5
        assert RewardConfig().confidence_source is ConfidenceSource.SCORING_SEGMENT

    def test_scoring_segment_source_uses_the_scoring_response(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        scorer = FakeScorer(
            scores={"r1": "<analysis>ok</analysis><confidence>0.8</confidence>"}
        )
        result = reward_entry_harness.score(
            [example_rollouts.make()],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.reward == pytest.approx(1.48)
        assert entry.diagnostic.format == 1
        assert entry.diagnostic.outcome == 1
        assert entry.diagnostic.confidence == pytest.approx(0.8)
        assert entry.diagnostic.parse_status is ParseStatus.SUCCESS
        assert entry.diagnostic.brier_term == pytest.approx(0.96)
        assert len(scorer.score_requests) == 1
        assert scorer.reask_requests == []

    def test_parse_failure_reasks_once_with_the_paper_sentence(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        scorer = FakeScorer(
            scores={"r1": "<analysis>no number</analysis>"},
            reasks={"r1": "80"},
        )
        result = reward_entry_harness.score(
            [example_rollouts.make()],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.diagnostic.parse_status is ParseStatus.REASKED_SUCCESS
        assert entry.diagnostic.confidence == pytest.approx(0.8)
        assert entry.reward == pytest.approx(1.48)
        assert len(scorer.reask_requests) == 1
        request = scorer.reask_requests[0]
        assert request.prompt == ConfidenceParser.REASK_PROMPT
        assert request.previous_response == "<analysis>no number</analysis>"
        assert request.record.rollout_id == "r1"

    def test_reask_happens_at_most_once_then_the_value_is_imputed(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        scorer = FakeScorer(
            scores={"r1": "<analysis>no number</analysis>"},
            reasks={"r1": "still no number"},
        )
        result = reward_entry_harness.score(
            [example_rollouts.make()],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.diagnostic.parse_status is ParseStatus.IMPUTED
        assert entry.diagnostic.confidence == pytest.approx(0.5)
        assert entry.reward == pytest.approx(1.375)
        assert len(scorer.reask_requests) == 1

    def test_imputation_uses_the_group_mean_of_valid_confidences(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        records = [
            example_rollouts.make("r1", "g1"),
            example_rollouts.make("r2", "g1"),
            example_rollouts.make("r3", "g1"),
        ]
        scorer = FakeScorer(
            scores={
                "r1": "<confidence>0.6</confidence>",
                "r2": "<analysis>bad</analysis>",
                "r3": "<confidence>0.8</confidence>",
            },
            reasks={"r2": "bad"},
        )
        result = reward_entry_harness.score(
            records, scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        )

        assert result.entries[1].diagnostic.parse_status is ParseStatus.IMPUTED
        assert result.entries[1].diagnostic.confidence == pytest.approx(0.7)
        assert result.entries[1].reward == pytest.approx(1.455)
        assert result.entries[0].diagnostic.confidence == pytest.approx(0.6)
        assert result.entries[2].diagnostic.confidence == pytest.approx(0.8)

    def test_a_group_with_no_valid_confidence_falls_back_to_half(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        records = [example_rollouts.make("r1", "g1"), example_rollouts.make("r2", "g1")]
        scorer = FakeScorer(
            scores={"r1": "bad", "r2": "bad"},
            reasks={"r1": "bad", "r2": "bad"},
        )
        result = reward_entry_harness.score(
            records, scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        )

        assert [entry.diagnostic.confidence for entry in result.entries] == pytest.approx(
            [0.5, 0.5]
        )
        assert all(
            entry.diagnostic.parse_status is ParseStatus.IMPUTED
            for entry in result.entries
        )

    def test_rollout_tag_source_reads_confidence_from_the_solve_segment(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        solve_segment = (
            "<think>3 + 4 = 7</think>\n<answer>7</answer>\n"
            "<analysis>checked</analysis>\n<confidence>0.8</confidence>"
        )
        scorer = FakeScorer()
        result = reward_entry_harness.score(
            [example_rollouts.make(solve_segment=solve_segment)],
            scorer,
            RewardConfig(ConfidenceSource.ROLLOUT_TAG),
        )

        entry = result.entries[0]
        assert entry.diagnostic.parse_status is ParseStatus.SUCCESS
        assert entry.diagnostic.confidence == pytest.approx(0.8)
        assert entry.diagnostic.format == 1
        assert entry.reward == pytest.approx(1.48)
        assert scorer.score_requests == []
        assert scorer.reask_requests == []

    def test_rollout_tag_parse_failure_is_a_format_failure(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        solve_segment = (
            "<think>3 + 4 = 7</think>\n<answer>7</answer>\n"
            "<analysis>checked</analysis>\n<confidence>high</confidence>"
        )
        result = reward_entry_harness.score(
            [example_rollouts.make(solve_segment=solve_segment)],
            FakeScorer(),
            RewardConfig(ConfidenceSource.ROLLOUT_TAG),
        )

        entry = result.entries[0]
        assert entry.diagnostic.parse_status is ParseStatus.FAILED
        assert entry.diagnostic.confidence is None
        assert entry.diagnostic.format == 0
        assert entry.reward == 0.0

    def test_none_source_uses_only_format_and_outcome(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        result = reward_entry_harness.score(
            [example_rollouts.make()],
            FakeScorer(),
            RewardConfig(ConfidenceSource.NONE),
        )

        entry = result.entries[0]
        assert entry.reward == pytest.approx(1.0)
        assert entry.diagnostic.format == 1
        assert entry.diagnostic.outcome == 1
        assert entry.diagnostic.confidence is None
        assert entry.diagnostic.parse_status is ParseStatus.NOT_APPLICABLE
        assert entry.diagnostic.brier_term == 0.0

    def test_format_failure_zeroes_the_whole_reward(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})
        result = reward_entry_harness.score(
            [example_rollouts.make(solve_segment="<answer>7</answer>")],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.diagnostic.format == 0
        assert entry.diagnostic.outcome == 0
        assert entry.diagnostic.brier_term == 0.0
        assert entry.diagnostic.confidence == pytest.approx(0.8)
        assert entry.reward == 0.0

    def test_calibration_report_aggregates_the_diagnostics(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        records = [
            example_rollouts.make("r1", "g1", "<think>ok</think><answer>7</answer>"),
            example_rollouts.make("r2", "g1", "<think>bad</think><answer>8</answer>"),
        ]
        scorer = FakeScorer(
            scores={
                "r1": "<confidence>0.9</confidence>",
                "r2": "<confidence>0.4</confidence>",
            }
        )
        result = reward_entry_harness.score(
            records, scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        )

        report = result.calibration
        assert report.n == 2
        assert report.auroc == pytest.approx(1.0)
        assert report.brier_score == pytest.approx(0.085)
        assert report.ece == pytest.approx(0.25)

    def test_entries_keep_the_input_order(self):
        example_rollouts = ExampleRollouts()
        reward_entry_harness = RewardEntryHarness()
        records = [
            example_rollouts.make("r1"),
            example_rollouts.make("r2"),
            example_rollouts.make("r3"),
        ]
        scorer = FakeScorer(
            scores={
                "r1": "<confidence>0.1</confidence>",
                "r2": "<confidence>0.2</confidence>",
                "r3": "<confidence>0.3</confidence>",
            }
        )
        result = reward_entry_harness.score(
            records, scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        )
        assert [entry.diagnostic.rollout_id for entry in result.entries] == [
            "r1",
            "r2",
            "r3",
        ]
