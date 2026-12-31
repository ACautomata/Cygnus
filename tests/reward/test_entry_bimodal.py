"""The bimodal shape through the reward entry, its highest seam."""

import pytest

from cygnus.reward.calibration import CalibrationReport, Calibrator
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
    RewardFormula,
)
from cygnus.reward.scorer import Scorer
from tests.reward.fakes import FakeScorer
import unittest


class BimodalRollouts:
    """Builds the rollout records used by the bimodal entry tests."""

    def make(
        self,
        rollout_id: str = "r1",
        group_id: str = "g1",
        answer: str = "7",
        gold_answer: str = "7",
    ) -> RolloutRecord:
        return RolloutRecord(
            rollout_id=rollout_id,
            group_id=group_id,
            question="What is 3 + 4?",
            solve_segment=f"<think>3 + 4 = {answer}</think>\n<answer>{answer}</answer>",
            gold_answer=gold_answer,
        )


class BimodalEntryHarness:
    """Builds the reward entry with its real collaborators at the score_batch seam."""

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

    def four_corners(self, config: RewardConfig) -> BatchResult:
        records = [
            self.rollouts.make("correct_sure", answer="7"),
            self.rollouts.make("wrong_unsure", answer="8"),
            self.rollouts.make("correct_unsure", answer="7"),
            self.rollouts.make("wrong_sure", answer="8"),
        ]
        scorer = FakeScorer(
            scores={
                "correct_sure": "<confidence>1.0</confidence>",
                "wrong_unsure": "<confidence>0.0</confidence>",
                "correct_unsure": "<confidence>0.0</confidence>",
                "wrong_sure": "<confidence>1.0</confidence>",
            }
        )
        return self.score(records, scorer, config)

    @property
    def rollouts(self) -> BimodalRollouts:
        return BimodalRollouts()


class EntryBimodalScenario:
    def bimodal_config(self, tau: float = 0.2) -> RewardConfig:
        return RewardConfig(
            ConfidenceSource.SCORING_SEGMENT,
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=tau,
        )


scenario = EntryBimodalScenario()


class TestEntryBimodal(unittest.TestCase):
    def _fixture_bimodal_entry(self):
        return BimodalEntryHarness()

    def _fixture_bimodal_rollouts(self):
        return BimodalRollouts()

    def test_config_defaults_to_the_paper_shape_at_tau_two_tenths(self):
        config = RewardConfig()

        assert config.reward_shape is RewardShapeKind.PAPER
        assert config.reward_tau == 0.2
        assert RewardConfig(reward_shape="bimodal").reward_shape is (
            RewardShapeKind.BIMODAL
        )
        assert RewardConfig(reward_tau=1).reward_tau == 1.0

    def test_config_rejects_bimodal_without_a_confidence_source(self):
        with pytest.raises(ValueError) as excinfo:
            RewardConfig(
                ConfidenceSource.NONE,
                reward_shape=RewardShapeKind.BIMODAL,
            )

        message = str(excinfo.value)
        assert "bimodal" in message
        assert "none" in message

        with pytest.raises(ValueError):
            RewardConfig("none", reward_shape="bimodal")

    def test_bimodal_entry_takes_the_four_corner_rewards_exactly(self):
        bimodal_entry = self._fixture_bimodal_entry()
        result = bimodal_entry.four_corners(scenario.bimodal_config())

        assert [entry.reward for entry in result.entries] == pytest.approx(
            [1.5, 1.3, 0.7, 0.05]
        )

    def test_bimodal_entry_reports_the_gate_and_the_shape_term(self):
        bimodal_entry = self._fixture_bimodal_entry()
        result = bimodal_entry.four_corners(scenario.bimodal_config())

        assert [entry.diagnostic.gate for entry in result.entries] == pytest.approx(
            [1.0, 0.0, 0.0, 1.0]
        )
        assert [
            entry.diagnostic.shape_term for entry in result.entries
        ] == pytest.approx([0.0, 0.3, -0.3, -0.45])
        assert [entry.diagnostic.brier_term for entry in result.entries] == (
            pytest.approx([1.0, 1.0, 0.0, 0.0])
        )
        assert all(
            entry.diagnostic.reward_shape == "bimodal"
            for entry in result.entries
        )

    def test_paper_entry_leaves_the_shape_terms_unset(self):
        bimodal_rollouts = self._fixture_bimodal_rollouts()
        bimodal_entry = self._fixture_bimodal_entry()
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

        result = bimodal_entry.score(
            [bimodal_rollouts.make()],
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
        )

        entry = result.entries[0]
        assert entry.reward == pytest.approx(1.48)
        assert entry.diagnostic.reward_shape == "paper"
        assert entry.diagnostic.gate is None
        assert entry.diagnostic.shape_term is None

    def test_bimodal_entry_still_zeroes_a_format_failure(self):
        bimodal_rollouts = self._fixture_bimodal_rollouts()
        bimodal_entry = self._fixture_bimodal_entry()
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment="<answer>7</answer>",
            gold_answer="7",
        )
        scorer = FakeScorer(scores={"r1": "<confidence>0.9</confidence>"})

        result = bimodal_entry.score([record], scorer, scenario.bimodal_config())

        entry = result.entries[0]
        assert entry.reward == 0.0
        assert entry.diagnostic.format == 0
        assert entry.diagnostic.brier_term == 0.0
        assert entry.diagnostic.gate is None
        assert entry.diagnostic.shape_term == 0.0
        assert entry.diagnostic.reward_shape == "bimodal"

    def test_bimodal_entry_keeps_the_group_mean_imputation(self):
        bimodal_rollouts = self._fixture_bimodal_rollouts()
        bimodal_entry = self._fixture_bimodal_entry()
        records = [
            bimodal_rollouts.make("r1", "g1"),
            bimodal_rollouts.make("r2", "g1"),
            bimodal_rollouts.make("r3", "g1"),
        ]
        scorer = FakeScorer(
            scores={
                "r1": "<confidence>0.6</confidence>",
                "r2": "<analysis>bad</analysis>",
                "r3": "<confidence>0.8</confidence>",
            },
            reasks={"r2": "bad"},
        )

        result = bimodal_entry.score(records, scorer, scenario.bimodal_config())

        entry = result.entries[1]
        assert entry.diagnostic.parse_status is ParseStatus.IMPUTED
        assert entry.diagnostic.confidence == pytest.approx(0.7)
        assert entry.diagnostic.gate == pytest.approx(0.772384, abs=1e-6)
        assert entry.diagnostic.brier_term == pytest.approx(0.91)
        assert entry.reward == pytest.approx(1.317907, abs=1e-6)
        assert entry.diagnostic.shape_term == pytest.approx(-0.137093, abs=1e-6)

    def test_bimodal_entry_reads_tau_from_the_config(self):
        bimodal_rollouts = self._fixture_bimodal_rollouts()
        bimodal_entry = self._fixture_bimodal_entry()
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

        narrow = bimodal_entry.score(
            [bimodal_rollouts.make()], scorer, scenario.bimodal_config(tau=0.2)
        )
        wide = bimodal_entry.score(
            [bimodal_rollouts.make()], scorer, scenario.bimodal_config(tau=0.3)
        )

        assert narrow.entries[0].diagnostic.gate == pytest.approx(
            0.874373, abs=1e-6
        )
        assert wide.entries[0].diagnostic.gate == pytest.approx(
            0.838666, abs=1e-6
        )

    def test_bimodal_entry_produces_a_calibration_report(self):
        bimodal_entry = self._fixture_bimodal_entry()
        result = bimodal_entry.four_corners(scenario.bimodal_config())

        report = result.calibration
        assert report.n == 4
        assert report.auroc is not None
        assert 0.0 <= report.auroc <= 1.0
        assert report.brier_score is not None

    def test_calibration_is_identical_across_shapes(self):
        bimodal_rollouts = self._fixture_bimodal_rollouts()
        bimodal_entry = self._fixture_bimodal_entry()
        records = [
            bimodal_rollouts.make("r1", answer="7"),
            bimodal_rollouts.make("r2", answer="8"),
        ]
        scorer = FakeScorer(
            scores={
                "r1": "<confidence>0.9</confidence>",
                "r2": "<confidence>0.4</confidence>",
            }
        )

        paper = bimodal_entry.score(
            records, scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        )
        bimodal = bimodal_entry.score(records, scorer, scenario.bimodal_config())

        assert isinstance(bimodal.calibration, CalibrationReport)
        assert bimodal.calibration == paper.calibration
