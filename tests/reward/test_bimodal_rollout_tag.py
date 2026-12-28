"""Bimodal + ROLLOUT_TAG with an unparsable confidence never reaches the gate.

``BimodalRewardShape.compose`` raises when format is valid but confidence is
None. Under ``ConfidenceSource.ROLLOUT_TAG`` the ``tabc`` format rule requires
the trailing confidence tag to parse as a float in [0, 1], so an unparsable tag
fails the format gate first. This test pins that the combination yields a zero
reward rather than the shape's missing-confidence error, which is why the config
is allowed to exist.
"""

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RewardEntry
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
    RewardFormula,
)
from tests.reward.fakes import FakeScorer
import unittest


class RolloutTagHarness:
    def record(self, segment: str) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment=segment,
            gold_answer="4",
        )

    def score(self, segment: str):
        confidence_parser = ConfidenceParser()
        entry = RewardEntry(
            scorer=FakeScorer(scores={}),
            config=RewardConfig(
                ConfidenceSource.ROLLOUT_TAG,
                reward_shape=RewardShapeKind.BIMODAL,
            ),
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )
        return entry.score_batch([self.record(segment)]).entries[0]


class TestBimodalRolloutTag(unittest.TestCase):
    def test_unparsable_rollout_tag_confidence_fails_the_format_gate_before_the_gate(self):
        segment = (
            "<think>2 + 2 = 4</think><answer>4</answer>"
            "<analysis>Direct.</analysis><confidence>very sure</confidence>"
        )

        reward = RolloutTagHarness().score(segment)

        assert reward.reward == 0.0
        assert reward.diagnostic.format == 0
        assert reward.diagnostic.confidence is None
        assert reward.diagnostic.parse_status is ParseStatus.FAILED
        assert reward.diagnostic.gate is None

    def test_a_parsable_rollout_tag_confidence_reaches_the_bimodal_gate(self):
        segment = (
            "<think>2 + 2 = 4</think><answer>4</answer>"
            "<analysis>Direct.</analysis><confidence>1.0</confidence>"
        )

        reward = RolloutTagHarness().score(segment)

        assert reward.diagnostic.format == 1
        assert reward.diagnostic.outcome == 1
        assert reward.reward == 1.5
        assert reward.diagnostic.gate == 1.0
