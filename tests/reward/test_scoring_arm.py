"""The rubric-rlcr-st arm's configuration and trajectory value objects."""

import unittest
import pytest

from cygnus.reward.model import ConfidenceSource, RewardShapeKind
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.reward.scoring_arm import (
    ARM_NAME,
    DualSegmentSample,
    ScoringTrainingConfig,
    SegmentTrajectory,
    SegmentType,
)

PRODUCTION_PATH = "cygnus/reward/scoring_arm.py"

class TestScoringArm(unittest.TestCase):

    def test_config_defaults_match_the_rubric_rlcr_st_arm(self):
        config = ScoringTrainingConfig()

        assert ARM_NAME == "rubric-rlcr-st"
        assert config.arm_name == "rubric-rlcr-st"
        assert config.scoring_temperature == 0.7
        assert config.scoring_top_p == 1.0
        assert config.scoring_loss_weight == 1.0
        assert config.rubric_version == ReflectiveRubric.VERSION
        assert config.prompt_hash == ReflectiveRubric().template_hash()
        assert config.reward_shape is RewardShapeKind.PAPER
        assert config.confidence_source is ConfidenceSource.SCORING_SEGMENT

    def test_provenance_records_arm_rubric_hash_sampling_and_weight(self):
        config = ScoringTrainingConfig()

        assert config.provenance() == {
            "arm": "rubric-rlcr-st",
            "rubric_version": ReflectiveRubric.VERSION,
            "prompt_hash": ReflectiveRubric().template_hash(),
            "scoring_temperature": 0.7,
            "scoring_top_p": 1.0,
            "scoring_loss_weight": 1.0,
        }

    def test_scoring_sampling_params_are_sampling_not_greedy(self):
        config = ScoringTrainingConfig()

        params = config.scoring_sampling_params(max_tokens=512)

        assert params["temperature"] == 0.7
        assert params["top_p"] == 1.0
        assert params["top_k"] == -1
        assert params["max_tokens"] == 512
        assert params["temperature"] != 0.0

    def test_bimodal_reward_shape_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="bimodal"):
            ScoringTrainingConfig(reward_shape=RewardShapeKind.BIMODAL)

    def test_async_or_deferred_scoring_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="synchronous"):
            ScoringTrainingConfig(asynchronous=True)
        with pytest.raises(ValueError, match="synchronous"):
            ScoringTrainingConfig(deferred_scoring=True)

    def test_confidence_source_none_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="scoring_segment"):
            ScoringTrainingConfig(confidence_source=ConfidenceSource.NONE)

    def test_unsupported_arm_settings_are_rejected(self):
        for overrides in [
            {"scoring_temperature": 0.0},
            {"scoring_temperature": 0.8},
            {"scoring_top_p": 0.9},
            {"scoring_loss_weight": 0.5},
            {"arm_name": "rubric-rlcr"},
        ]:
            with self.subTest(overrides=overrides):
                with pytest.raises(ValueError):
                    ScoringTrainingConfig(**overrides)

    def test_from_environment_reads_matching_provenance(self):
        prompt_hash = ReflectiveRubric().template_hash()
        config = ScoringTrainingConfig.from_environment(
            {
                "CYGNUS_SCORING_ARM": "rubric-rlcr-st",
                "CYGNUS_RUBRIC_VERSION": ReflectiveRubric.VERSION,
                "CYGNUS_SCORING_PROMPT_HASH": prompt_hash,
                "CYGNUS_SCORING_TEMPERATURE": "0.7",
                "CYGNUS_SCORING_TOP_P": "1.0",
                "CYGNUS_SCORING_LOSS_WEIGHT": "1.0",
                "CYGNUS_REWARD_SHAPE": "paper",
                "CYGNUS_CONFIDENCE_SOURCE": "scoring_segment",
            }
        )

        assert config.rubric_version == ReflectiveRubric.VERSION
        assert config.prompt_hash == prompt_hash
        assert config.provenance()["prompt_hash"] == prompt_hash

    def test_from_environment_without_provenance_uses_the_reflective_rubric(self):
        config = ScoringTrainingConfig.from_environment({})

        assert config.rubric_version == ReflectiveRubric.VERSION
        assert config.prompt_hash == ReflectiveRubric().template_hash()

    def test_from_environment_rejects_a_mismatched_prompt_hash(self):
        with pytest.raises(ValueError) as error:
            ScoringTrainingConfig.from_environment(
                {"CYGNUS_SCORING_PROMPT_HASH": "abc123"}
            )

        message = str(error.value)
        assert "CYGNUS_SCORING_PROMPT_HASH" in message
        assert ReflectiveRubric().template_hash() in message

    def test_from_environment_rejects_a_mismatched_rubric_version(self):
        with pytest.raises(ValueError) as error:
            ScoringTrainingConfig.from_environment(
                {"CYGNUS_RUBRIC_VERSION": "reflective-v0"}
            )

        message = str(error.value)
        assert "CYGNUS_RUBRIC_VERSION" in message
        assert ReflectiveRubric.VERSION in message

    def test_from_environment_rejects_bimodal_and_deferred_scoring(self):
        with pytest.raises(ValueError, match="bimodal"):
            ScoringTrainingConfig.from_environment({"CYGNUS_REWARD_SHAPE": "bimodal"})
        with pytest.raises(ValueError, match="synchronous"):
            ScoringTrainingConfig.from_environment({"CYGNUS_DEFERRED_SCORING": "1"})
        with pytest.raises(ValueError, match="synchronous"):
            ScoringTrainingConfig.from_environment({"CYGNUS_TRAINER_MODE": "colocate_async"})

    def test_from_environment_rejects_an_empty_reward_shape_with_a_clear_error(self):
        with pytest.raises(ValueError, match="CYGNUS_REWARD_SHAPE"):
            ScoringTrainingConfig.from_environment({"CYGNUS_REWARD_SHAPE": ""})
        with pytest.raises(ValueError, match="CYGNUS_REWARD_SHAPE"):
            ScoringTrainingConfig.from_environment({"CYGNUS_REWARD_SHAPE": "paperish"})

    def test_from_environment_rejects_an_unknown_confidence_source_clearly(self):
        with pytest.raises(ValueError, match="CYGNUS_CONFIDENCE_SOURCE"):
            ScoringTrainingConfig.from_environment({"CYGNUS_CONFIDENCE_SOURCE": ""})

    def test_segment_trajectory_retains_identity_tokens_mask_logprobs_and_step(self):
        trajectory = ScoringArmFixture().make_trajectory()

        assert trajectory.training_uid == "q-1:solve"
        assert trajectory.effective_tokens == 2
        assert trajectory.prompt_ids == (1, 2)
        assert trajectory.response_ids == (3, 4, 5)
        assert trajectory.response_mask == (1, 1, 0)
        assert trajectory.old_logprobs == (-0.1, -0.2, -0.3)
        assert trajectory.weight_step == 7
        assert SegmentTrajectory.from_dict(trajectory.to_dict()) == trajectory

    def test_segment_trajectory_rejects_mismatched_lengths_and_masks(self):
        with pytest.raises(ValueError):
            ScoringArmFixture().make_trajectory(response_mask=(1, 1))
        with pytest.raises(ValueError):
            ScoringArmFixture().make_trajectory(response_mask=(1, 2, 0))
        with pytest.raises(ValueError):
            ScoringArmFixture().make_trajectory(old_logprobs=(-0.1,))
        with pytest.raises(ValueError):
            ScoringArmFixture().make_trajectory(question_group="")
        with pytest.raises(ValueError):
            ScoringArmFixture().make_trajectory(source_rollout_id="")

    def test_dual_segment_sample_accepts_one_solve_and_one_scoring_segment(self):
        solve = ScoringArmFixture().make_trajectory()
        scoring = ScoringArmFixture().make_trajectory(
            segment_type=SegmentType.SCORING,
            prompt_ids=(10, 11),
            response_ids=(12, 13),
            response_mask=(1, 1),
            old_logprobs=(-0.4, -0.5),
            prompt_hash="hash",
        )

        sample = DualSegmentSample(solve=solve, scoring=scoring)

        assert sample.solve.training_uid == "q-1:solve"
        assert sample.scoring.training_uid == "q-1:scoring"
        assert sample.weight_step == 7

    def test_dual_segment_sample_rejects_mixed_group_source_or_step(self):
        solve = ScoringArmFixture().make_trajectory()
        scoring = ScoringArmFixture().make_trajectory(segment_type=SegmentType.SCORING)

        with pytest.raises(ValueError, match="question_group"):
            DualSegmentSample(
                solve=solve,
                scoring=ScoringArmFixture().make_trajectory(
                    segment_type=SegmentType.SCORING, question_group="q-2"
                ),
            )
        with pytest.raises(ValueError, match="source_rollout_id"):
            DualSegmentSample(
                solve=solve,
                scoring=ScoringArmFixture().make_trajectory(
                    segment_type=SegmentType.SCORING, source_rollout_id="q-1:9"
                ),
            )
        with pytest.raises(ValueError, match="behavior policy"):
            DualSegmentSample(
                solve=solve,
                scoring=ScoringArmFixture().make_trajectory(
                    segment_type=SegmentType.SCORING, weight_step=8
                ),
            )
        with pytest.raises(ValueError):
            DualSegmentSample(solve=scoring, scoring=solve)

    def test_dual_segment_sample_requires_both_behavior_policy_weight_steps(self):
        scoring = ScoringArmFixture().make_trajectory(
            segment_type=SegmentType.SCORING,
            prompt_ids=(10, 11),
            response_ids=(12, 13),
            response_mask=(1, 1),
            old_logprobs=(-0.4, -0.5),
        )

        with pytest.raises(ValueError, match="behavior policy"):
            DualSegmentSample(
                solve=ScoringArmFixture().make_trajectory(weight_step=None), scoring=scoring
            )
        with pytest.raises(ValueError, match="behavior policy"):
            DualSegmentSample(
                solve=ScoringArmFixture().make_trajectory(),
                scoring=ScoringArmFixture().make_trajectory(
                    segment_type=SegmentType.SCORING,
                    prompt_ids=(10, 11),
                    response_ids=(12, 13),
                    response_mask=(1, 1),
                    old_logprobs=(-0.4, -0.5),
                    weight_step=None,
                ),
            )


class ScoringArmFixture:
    """Deterministic construction for this module's external-contract tests."""

    def make_trajectory(self, **overrides):
        values = {
            "segment_type": SegmentType.SOLVE,
            "question_group": "q-1",
            "source_rollout_id": "q-1:0",
            "prompt_ids": (1, 2),
            "response_ids": (3, 4, 5),
            "response_mask": (1, 1, 0),
            "old_logprobs": (-0.1, -0.2, -0.3),
            "weight_step": 7,
        }
        values.update(overrides)
        return SegmentTrajectory(**values)
