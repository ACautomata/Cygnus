"""Kernel-owned invariants: tau validity, the paper comparison weight, selector seam.

These tests observe behavior at the kernel's public seams. The tau rule lives
in ``RewardConfig``; the bimodal shape compares against the injected paper
weight instead of a hidden constant; and the reward entry accepts the shape
selector as an injectable collaborator.
"""

import unittest
import pytest

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.shape import (
    BimodalCorners,
    BimodalRewardShape,
    ConfidenceGate,
    ShapeComposition,
)
from tests.reward.fakes import FakeScorer

from cygnus.reward.model import RolloutRecord

FORMULA = RewardFormula()


class TauCases:
    def only(self) -> ConfidenceSource:
        return ConfidenceSource.SCORING_SEGMENT


class TestConfigInvariants(unittest.TestCase):

    def test_config_rejects_a_non_positive_tau_and_names_the_value(self):
        for tau in [0.0, -0.1]:
            with self.subTest(tau=tau):
                with pytest.raises(ValueError) as excinfo:
                    RewardConfig(TauCases().only(), reward_tau=tau)

                message = str(excinfo.value)
                assert "reward_tau" in message
                assert str(tau) in message

    def test_config_accepts_a_positive_tau(self):
        config = RewardConfig(TauCases().only(), reward_tau=0.35)

        assert config.reward_tau == 0.35

    def test_bimodal_shape_compares_against_the_injected_paper_weight(self):
        shape = BimodalRewardShape(
            BimodalCorners(), ConfidenceGate(tau=0.2), FORMULA, paper_brier_coefficient=0.0
        )

        # With a zero paper weight, the paper reference is the outcome-only reward
        # (1.0 correct, 0.5 wrong), so the shape term is the bimodal reward minus
        # that. This is only observable if the injected weight is honored.
        correct = shape.compose(True, 1, 0.8)
        wrong = shape.compose(True, 0, 0.8)

        assert correct.shape_term == pytest.approx(correct.reward - 1.0)
        assert wrong.shape_term == pytest.approx(wrong.reward - 0.5)

    def test_bimodal_shape_defaults_to_the_paper_arm_weight(self):
        shape = BimodalRewardShape(BimodalCorners(), ConfidenceGate(tau=0.2), FORMULA)

        composition = shape.compose(True, 1, 0.8)

        # 0.5 paper weight with brier term 0.96: paper reward is 1.48.
        assert composition.shape_term == pytest.approx(composition.reward - 1.48)


class FixedShape:
    """A stand-in reward shape the entry must use when a selector returns it."""

    name = "fixed"

    def compose(self, format_valid, outcome, confidence):
        return ShapeComposition(
            reward=42.0 if format_valid else 0.0,
            brier_term=0.0,
            shape_term=None,
            gate=None,
        )


class FixedSelector:
    """A selector that yields the fixed shape, recording its use."""

    def __init__(self):
        self.calls = []

    def select(self, config, formula):
        self.calls.append((config, formula))
        return FixedShape()


class ConfigInvariantsScenario:
    def entry_with_selector(self, selector):
        confidence_parser = ConfidenceParser()
        return RewardEntry(
            scorer=FakeScorer(scores={"r1": "<confidence>0.5</confidence>"}),
            config=RewardConfig(
                ConfidenceSource.SCORING_SEGMENT,
                reward_shape=RewardShapeKind.PAPER,
            ),
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=FORMULA,
            calibrator=Calibrator(),
            shape_selector=selector,
        )


scenario = ConfigInvariantsScenario()


class TestConfigInvariants2(unittest.TestCase):

    def test_entry_uses_the_injected_shape_selector(self):
        selector = FixedSelector()
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment="<think>2 + 2 = 4</think>\n<answer>4</answer>",
            gold_answer="4",
        )

        entry = scenario.entry_with_selector(selector)
        result = entry.score_batch([record])

        assert len(selector.calls) == 1
        assert entry.shape is not None and entry.shape.name == "fixed"
        assert result.entries[0].reward == 42.0
