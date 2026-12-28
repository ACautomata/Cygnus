"""Replay recorded scoring segments through the reward kernel's replay seam."""

import pytest

from cygnus.adapters import verl_reward
from cygnus.adapters.reward_entry import RewardEntryFactory
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RewardConfig,
    RewardShapeKind,
    RolloutRecord,
)
from cygnus.reward.recorded import (
    RecordedBatchScoring,
    RecordedScorer,
    RolloutScoreRecording,
)
import unittest


class ReplayRollouts:
    """Builds rollout records and AgentLoop recordings for replay tests."""

    def record(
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
            solve_segment=(
                f"<think>3 + 4 = {answer}</think>"
                f"<answer>{answer}</answer>"
            ),
            gold_answer=gold_answer,
        )

    def recording(self, score_text: str) -> RolloutScoreRecording:
        return RolloutScoreRecording(
            score_text=score_text,
            parse_status=ParseStatus.SUCCESS.value,
        )


class TestRecorded(unittest.TestCase):
    def setUp(self):
        self.replay_rollouts = ReplayRollouts()

    def test_recorded_batch_scoring_replays_a_recorded_confidence(self):
        replay_rollouts = self.replay_rollouts
        records = [replay_rollouts.record()]
        recordings = {
            "r1": replay_rollouts.recording(
                "<analysis>Direct.</analysis><confidence>0.8</confidence>"
            )
        }

        result = RecordedBatchScoring(
            RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        ).score(records, recordings)

        entry = result.entries[0]
        assert entry.reward == pytest.approx(1.48)
        assert entry.diagnostic.rollout_id == "r1"
        assert entry.diagnostic.format == 1
        assert entry.diagnostic.outcome == 1
        assert entry.diagnostic.confidence == pytest.approx(0.8)
        assert entry.diagnostic.parse_status is ParseStatus.SUCCESS
        assert entry.diagnostic.brier_term == pytest.approx(0.96)
        assert result.calibration.n == 1

    def test_recorded_batch_scoring_matches_the_factory_replay_path(self):
        replay_rollouts = self.replay_rollouts
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        monkeypatch.delenv("CYGNUS_REWARD_TAU", raising=False)
        records = [
            replay_rollouts.record("r1", "g1", answer="7"),
            replay_rollouts.record("r2", "g1", answer="8"),
        ]
        recordings = {
            "r1": replay_rollouts.recording("<confidence>0.9</confidence>"),
            "r2": replay_rollouts.recording("<confidence>0.4</confidence>"),
        }
        factory = RewardEntryFactory()

        replayed = RecordedBatchScoring(
            factory.config(ConfidenceSource.SCORING_SEGMENT)
        ).score(records, recordings)
        legacy = factory.create(
            ConfidenceSource.SCORING_SEGMENT, RecordedScorer(recordings)
        ).score_batch(records)

        assert replayed == legacy

    def test_recorded_batch_scoring_imputes_a_failed_group_member(self):
        replay_rollouts = self.replay_rollouts
        records = [
            replay_rollouts.record("r1", "g1"),
            replay_rollouts.record("r2", "g1"),
            replay_rollouts.record("r3", "g1"),
        ]
        recordings = {
            "r1": replay_rollouts.recording("<confidence>0.6</confidence>"),
            "r2": RolloutScoreRecording(
                score_text="<analysis>bad</analysis>",
                reask_text="still bad",
            ),
            "r3": replay_rollouts.recording("<confidence>0.8</confidence>"),
        }

        result = RecordedBatchScoring(
            RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        ).score(records, recordings)

        entry = result.entries[1]
        assert entry.diagnostic.parse_status is ParseStatus.IMPUTED
        assert entry.diagnostic.confidence == pytest.approx(0.7)
        assert entry.diagnostic.brier_term == pytest.approx(0.91)
        assert entry.reward == pytest.approx(1.455)

    def test_recorded_batch_scoring_takes_shape_and_tau_from_its_config_only(self):
        replay_rollouts = self.replay_rollouts
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "not-a-shape")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "not-a-number")
        records = [replay_rollouts.record()]
        recordings = {
            "r1": replay_rollouts.recording("<confidence>0.8</confidence>")
        }
        bimodal = RewardConfig(
            ConfidenceSource.SCORING_SEGMENT,
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=0.3,
        )

        bimodal_result = RecordedBatchScoring(bimodal).score(
            records, recordings
        )
        paper_result = RecordedBatchScoring(
            RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        ).score(records, recordings)

        bimodal_entry = bimodal_result.entries[0]
        assert bimodal_entry.diagnostic.reward_shape == "bimodal"
        assert bimodal_entry.diagnostic.reward_tau == pytest.approx(0.3)
        assert bimodal_entry.diagnostic.gate == pytest.approx(
            0.838666, abs=1e-6
        )
        paper_entry = paper_result.entries[0]
        assert paper_entry.diagnostic.reward_shape == "paper"
        assert paper_entry.diagnostic.reward_tau is None
        assert paper_entry.diagnostic.gate is None

    def test_recorded_batch_scoring_rejects_non_scoring_segment_config(self):
        for source in [ConfidenceSource.ROLLOUT_TAG, ConfidenceSource.NONE]:
            with self.subTest(source=source):
                with pytest.raises(ValueError) as excinfo:
                    RecordedBatchScoring(RewardConfig(source))

                assert "scoring_segment" in str(excinfo.value)

    def test_recorded_scoring_types_are_exposed_from_kernel_and_verl_reward(self):
        assert verl_reward.RolloutScoreRecording is RolloutScoreRecording
        assert verl_reward.RecordedScorer is RecordedScorer
