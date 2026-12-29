"""Segment token-mean policy loss, joint update inputs, and telemetry."""

import math
from dataclasses import replace

import pytest

from cygnus.reward.scoring_arm import (
    ScoringTrainingConfig,
    SegmentTrajectory,
    SegmentType,
)
from cygnus.reward.segment_loss import (
    GradientEvidenceStatus,
    JointSegmentLossCombiner,
    PpoClipConfig,
    SegmentGradientEvidence,
    SegmentPolicySample,
    SegmentPolicySampleBuilder,
    SegmentTokenMeanPolicyLoss,
    SegmentUpdateAssembler,
)
from cygnus.reward.segment_training import (
    GrpoAdvantageEstimator,
    SegmentSampleInput,
    SegmentTrainingRowBuilder,
)
import unittest


class FakeOutcomeJudge:
    """Deterministic outcome judge comparing the extracted answer to gold."""

    def is_correct(self, gold_answer, answer):
        return str(answer) == str(gold_answer)


class SegmentLossFixture:
    """Deterministic construction for this module's external-contract tests."""

    def make_sample(self, segment_type=SegmentType.SOLVE, **overrides):
        values = {
            "segment_type": segment_type,
            "old_logprobs": (-1.0, -1.0, -1.0),
            "new_logprobs": (-1.0, -0.5, -1.0),
            "advantages": (2.0, 2.0, 2.0),
            "loss_mask": (1, 1, 0),
            "reward": 1.5,
            "advantage": 2.0,
            "confidence": None,
            "accepted": True,
            "parse_failed": False,
            "truncated": False,
        }
        values.update(overrides)
        return SegmentPolicySample(**values)

    def make_rows(self):
        def trajectory(segment_type, rollout_id, response_ids, old_logprobs):
            return SegmentTrajectory(
                segment_type=segment_type,
                question_group="q-1",
                source_rollout_id=rollout_id,
                prompt_ids=(1, 2),
                response_ids=response_ids,
                response_mask=(1,) * len(response_ids),
                old_logprobs=old_logprobs,
                weight_step=7,
            )

        def scoring_text(confidence):
            return (
                "<analysis>\n"
                "1. Uncertain reasoning: none.\n"
                "2. Calculation fidelity: checked.\n"
                "3. Independent verification: agrees.\n"
                "4. Answer alignment: matches.\n"
                "</analysis>\n"
                f"<confidence>{confidence}</confidence>"
            )

        samples = [
            SegmentSampleInput(
                solve=trajectory(
                    SegmentType.SOLVE, "q-1:0", (3, 4, 5), (-0.1, -0.2, -0.3)
                ),
                scoring=trajectory(
                    SegmentType.SCORING, "q-1:0", (20, 21), (-0.4, -0.5)
                ),
                question="What is 3 + 4?",
                solve_text="3 + 4 = 7</think><answer>7</answer>",
                scoring_text=scoring_text(0.8),
                gold_answer="7",
            ),
            SegmentSampleInput(
                solve=trajectory(
                    SegmentType.SOLVE, "q-1:1", (6, 7, 8), (-0.2, -0.3, -0.4)
                ),
                scoring=trajectory(
                    SegmentType.SCORING, "q-1:1", (22, 23), (-0.5, -0.6)
                ),
                question="What is 3 + 4?",
                solve_text="3 + 4 = 8</think><answer>8</answer>",
                scoring_text=scoring_text(0.7),
                gold_answer="7",
            ),
        ]
        batch = SegmentTrainingRowBuilder(
            outcome_judge=FakeOutcomeJudge()
        ).build(samples)
        return GrpoAdvantageEstimator().compute(
            batch.solve_rows + batch.scoring_rows
        ).rows


class TestSegmentLoss(unittest.TestCase):
    def test_segment_token_mean_divides_by_its_own_effective_tokens(self):
        sample = SegmentLossFixture().make_sample()

        result = SegmentTokenMeanPolicyLoss().compute([sample])

        # Token 0: ratio 1.0, surrogate -min(1*2, 1*2) = -2.0.
        # Token 1: ratio exp(0.5) > 1.2, clipped surrogate -min(exp(0.5)*2, 1.2*2) = -2.4.
        # Token 2 is masked out, so the mean divides by 2 effective tokens, not 3.
        assert result.effective_tokens == 2
        assert result.loss == pytest.approx((-2.0 - 2.4) / 2)
        assert result.segment_type is SegmentType.SOLVE

    def test_segment_token_mean_uses_standard_ppo_clip_both_directions(self):
        negative = SegmentLossFixture().make_sample(
            old_logprobs=(-1.0,),
            new_logprobs=(-2.0,),
            advantages=(-2.0,),
            loss_mask=(1,),
        )
        positive = SegmentLossFixture().make_sample(
            old_logprobs=(-1.0,),
            new_logprobs=(-0.2,),
            advantages=(2.0,),
            loss_mask=(1,),
        )

        loss = SegmentTokenMeanPolicyLoss(PpoClipConfig(clip_ratio=0.2))
        negative_result = loss.compute([negative])
        positive_result = loss.compute([positive])

        # ratio exp(-1) < 0.8 and advantage negative: clipped ratio 0.8 gives -min(-0.4*... )
        ratio = math.exp(-1.0)
        assert negative_result.loss == pytest.approx(
            -min(ratio * -2.0, 0.8 * -2.0)
        )
        assert positive_result.loss == pytest.approx(-2.0 * 1.2)

    def test_empty_effective_tokens_give_zero_loss_without_nan(self):
        masked_out = SegmentLossFixture().make_sample(
            loss_mask=(0, 0, 0),
            reward=0.0,
            advantage=0.0,
            accepted=False,
            parse_failed=True,
        )

        result = SegmentTokenMeanPolicyLoss().compute([masked_out])

        assert result.effective_tokens == 0
        assert result.loss == 0.0
        assert math.isfinite(result.loss)
        assert result.ratio_summary.token_count == 0

    def test_mixed_segment_types_in_one_loss_call_are_rejected(self):
        solve = SegmentLossFixture().make_sample()
        scoring = SegmentLossFixture().make_sample(
            segment_type=SegmentType.SCORING,
            old_logprobs=(-0.4, -0.5),
            new_logprobs=(-0.4, -0.5),
            advantages=(1.0, 1.0),
            loss_mask=(1, 1),
        )

        with pytest.raises(ValueError, match="segment types"):
            SegmentTokenMeanPolicyLoss().compute([solve, scoring])

    def test_ratio_summary_reports_logprob_ratio_and_clipped_fraction(self):
        sample = SegmentLossFixture().make_sample(
            old_logprobs=(-1.0, -1.0, -1.0),
            new_logprobs=(-1.0, -0.5, -1.0),
            advantages=(2.0, 2.0, 2.0),
            loss_mask=(1, 1, 0),
        )

        result = SegmentTokenMeanPolicyLoss().compute([sample])

        summary = result.ratio_summary
        assert summary.token_count == 2
        assert summary.mean_old_logprob == pytest.approx(-1.0)
        assert summary.mean_new_logprob == pytest.approx(-0.75)
        assert summary.mean_ratio == pytest.approx((1.0 + math.exp(0.5)) / 2)
        assert summary.min_ratio == pytest.approx(1.0)
        assert summary.max_ratio == pytest.approx(math.exp(0.5))
        assert summary.clipped_fraction == pytest.approx(0.5)

    def test_joint_loss_is_solve_plus_lambda_scoring_from_config_provenance(self):
        config = ScoringTrainingConfig()
        solve = SegmentTokenMeanPolicyLoss().compute(
            [SegmentLossFixture().make_sample(loss_mask=(1, 1, 1), new_logprobs=(-1.0, -1.0, -1.0))]
        )
        scoring = SegmentTokenMeanPolicyLoss().compute(
            [
                SegmentLossFixture().make_sample(
                    segment_type=SegmentType.SCORING,
                    old_logprobs=(-1.0, -1.0),
                    new_logprobs=(-1.0, -1.0),
                    advantages=(1.0, 1.0),
                    loss_mask=(1, 1),
                    reward=0.96,
                    advantage=1.0,
                )
            ]
        )

        joint = JointSegmentLossCombiner(config).combine(solve, scoring)

        assert config.provenance()["scoring_loss_weight"] == 1.0
        assert joint.scoring_weight == 1.0
        assert joint.solve_contribution == pytest.approx(solve.loss)
        assert joint.scoring_contribution == pytest.approx(scoring.loss)
        assert joint.total == pytest.approx(solve.loss + scoring.loss)

    def test_long_solve_segment_does_not_dilute_the_scoring_weight(self):
        long_solve = SegmentLossFixture().make_sample(
            old_logprobs=(-1.0,) * 100,
            new_logprobs=(-1.0,) * 100,
            advantages=(1.0,) * 100,
            loss_mask=(1,) * 100,
        )
        short_scoring = SegmentLossFixture().make_sample(
            segment_type=SegmentType.SCORING,
            old_logprobs=(-1.0, -1.0),
            new_logprobs=(-1.0, -1.0),
            advantages=(1.0, 1.0),
            loss_mask=(1, 1),
        )

        plan = SegmentUpdateAssembler().assemble([long_solve], [short_scoring])

        assert plan.solve.loss == pytest.approx(-1.0)
        assert plan.scoring.loss == pytest.approx(-1.0)
        # A merged 102-token mean would give scoring weight 2/102; separate
        # token-means keep it at lambda=1.
        assert plan.joint.total == pytest.approx(-2.0)

    def test_swapped_or_mixed_segment_losses_are_rejected(self):
        solve = SegmentTokenMeanPolicyLoss().compute([SegmentLossFixture().make_sample()])
        scoring = SegmentTokenMeanPolicyLoss().compute(
            [
                SegmentLossFixture().make_sample(
                    segment_type=SegmentType.SCORING,
                    old_logprobs=(-1.0,),
                    new_logprobs=(-1.0,),
                    advantages=(1.0,),
                    loss_mask=(1,),
                )
            ]
        )

        with pytest.raises(ValueError, match="solve"):
            JointSegmentLossCombiner().combine(scoring, solve)
        with pytest.raises(ValueError, match="scoring"):
            JointSegmentLossCombiner().combine(solve, solve)

    def test_token_weights_reproduce_the_joint_loss_over_a_shared_update(self):
        solve_samples = [
            SegmentLossFixture().make_sample(loss_mask=(1, 1, 0)),
            SegmentLossFixture().make_sample(
                old_logprobs=(-1.0, -1.0),
                new_logprobs=(-1.0, -0.5),
                advantages=(1.0, 1.0),
                loss_mask=(1, 1),
            ),
        ]
        scoring_samples = [
            SegmentLossFixture().make_sample(
                segment_type=SegmentType.SCORING,
                old_logprobs=(-1.0, -1.0),
                new_logprobs=(-1.0, -0.5),
                advantages=(0.5, 0.5),
                loss_mask=(1, 1),
            )
        ]

        plan = SegmentUpdateAssembler().assemble(solve_samples, scoring_samples)

        clip = PpoClipConfig()
        weighted = 0.0
        for samples, weights in (
            (solve_samples, plan.token_weights.solve),
            (scoring_samples, plan.token_weights.scoring),
        ):
            for sample, row_weights in zip(samples, weights):
                for surrogate, weight in zip(
                    sample.token_surrogates(clip), row_weights
                ):
                    weighted += surrogate * weight
        assert plan.token_weights.solve_effective_tokens == 4
        assert plan.token_weights.scoring_effective_tokens == 2
        assert plan.token_weights.solve[0][2] == 0.0
        assert plan.token_weights.solve[0][0] == pytest.approx(1 / 4)
        assert plan.token_weights.scoring[0][0] == pytest.approx(1 / 2)
        assert weighted == pytest.approx(plan.joint.total)

    def test_telemetry_reports_per_segment_tokens_reward_advantage_diversity_and_failures(self):
        solve_samples = [
            SegmentLossFixture().make_sample(reward=1.5, advantage=0.5, confidence=0.8),
            SegmentLossFixture().make_sample(reward=0.5, advantage=-0.5, confidence=0.8),
        ]
        scoring_samples = [
            SegmentLossFixture().make_sample(
                segment_type=SegmentType.SCORING,
                reward=0.96,
                advantage=0.4,
                confidence=0.8,
                loss_mask=(1, 1, 0),
            ),
            SegmentLossFixture().make_sample(
                segment_type=SegmentType.SCORING,
                reward=0.0,
                advantage=-0.4,
                confidence=None,
                loss_mask=(0, 0, 0),
                accepted=False,
                parse_failed=True,
            ),
            SegmentLossFixture().make_sample(
                segment_type=SegmentType.SCORING,
                reward=0.0,
                advantage=0.0,
                confidence=None,
                loss_mask=(0, 0, 0),
                accepted=False,
                parse_failed=False,
                truncated=True,
            ),
        ]

        plan = SegmentUpdateAssembler().assemble(solve_samples, scoring_samples)

        solve_telemetry, scoring_telemetry = plan.telemetry
        assert solve_telemetry.segment_type is SegmentType.SOLVE
        assert solve_telemetry.effective_tokens == 4
        assert solve_telemetry.rows == 2
        assert solve_telemetry.reward_mean == pytest.approx(1.0)
        assert solve_telemetry.advantage_mean == pytest.approx(0.0)
        assert solve_telemetry.nonzero_advantage_proportion == pytest.approx(1.0)
        assert solve_telemetry.unique_confidences == 1
        assert solve_telemetry.parse_failures == 0
        assert solve_telemetry.truncated == 0
        assert solve_telemetry.ratio_summary.token_count == 4
        assert scoring_telemetry.segment_type is SegmentType.SCORING
        assert scoring_telemetry.effective_tokens == 2
        assert scoring_telemetry.rows == 3
        assert scoring_telemetry.reward_mean == pytest.approx(0.96 / 3)
        assert scoring_telemetry.advantage_mean == pytest.approx(0.0)
        assert scoring_telemetry.nonzero_advantage_proportion == pytest.approx(2 / 3)
        assert scoring_telemetry.unique_confidences == 1
        assert scoring_telemetry.parse_failures == 1
        assert scoring_telemetry.truncated == 1
        assert scoring_telemetry.accepted == 1

    def test_gradient_norm_is_unavailable_without_training_stack_evidence(self):
        plan = SegmentUpdateAssembler().assemble([SegmentLossFixture().make_sample()], [])

        solve_telemetry = plan.telemetry[0]
        assert solve_telemetry.gradient_evidence.status is (
            GradientEvidenceStatus.UNAVAILABLE
        )
        assert solve_telemetry.gradient_evidence.gradient_norm is None
        assert solve_telemetry.gradient_evidence.reason
        # The loss value never stands in for a real gradient norm.
        assert solve_telemetry.gradient_evidence.gradient_norm != solve_telemetry.loss

    def test_gradient_norm_is_reported_when_the_training_stack_provides_it(self):
        evidence = (
            SegmentGradientEvidence(
                segment_type=SegmentType.SOLVE,
                status=GradientEvidenceStatus.AVAILABLE,
                gradient_norm=0.25,
            ),
            SegmentGradientEvidence(
                segment_type=SegmentType.SCORING,
                status=GradientEvidenceStatus.AVAILABLE,
                gradient_norm=0.125,
            ),
        )

        plan = SegmentUpdateAssembler().assemble(
            [SegmentLossFixture().make_sample()], [], gradient_evidence=evidence
        )

        assert plan.telemetry[0].gradient_evidence.gradient_norm == pytest.approx(
            0.25
        )
        assert plan.telemetry[1].gradient_evidence.gradient_norm == pytest.approx(
            0.125
        )

    def test_gradient_evidence_cannot_be_available_without_a_norm(self):
        with pytest.raises(ValueError, match="gradient_norm"):
            SegmentGradientEvidence(
                segment_type=SegmentType.SOLVE,
                status=GradientEvidenceStatus.AVAILABLE,
                gradient_norm=None,
            )
        with pytest.raises(ValueError, match="reason"):
            SegmentGradientEvidence(
                segment_type=SegmentType.SOLVE,
                status=GradientEvidenceStatus.UNAVAILABLE,
                gradient_norm=None,
                reason="",
            )

    def test_empty_scoring_segment_contributes_zero_loss_and_is_visible(self):
        plan = SegmentUpdateAssembler().assemble([SegmentLossFixture().make_sample()], [])

        assert plan.scoring.segment_type is SegmentType.SCORING
        assert plan.scoring.loss == 0.0
        assert plan.scoring.effective_tokens == 0
        assert plan.joint.total == pytest.approx(plan.solve.loss)
        assert plan.telemetry[1].rows == 0
        assert plan.telemetry[1].reward_mean is None
        assert plan.telemetry[1].nonzero_advantage_proportion is None

    def test_samples_from_training_rows_keep_independent_advantages_and_old_logprobs(self):
        solve_row, solve_row_2, scoring_row, scoring_row_2 = SegmentLossFixture().make_rows()

        solve_sample = SegmentPolicySampleBuilder().from_row(
            solve_row, (-0.1, -0.2, -0.3)
        )
        scoring_sample = SegmentPolicySampleBuilder().from_row(
            scoring_row, (-0.4, -0.5)
        )

        assert solve_sample.segment_type is SegmentType.SOLVE
        assert solve_sample.old_logprobs == (-0.1, -0.2, -0.3)
        assert solve_sample.advantages == (solve_row.advantage,) * 3
        assert scoring_sample.segment_type is SegmentType.SCORING
        assert scoring_sample.old_logprobs == (-0.4, -0.5)
        assert scoring_sample.advantages == (scoring_row.advantage,) * 2
        assert scoring_sample.advantages[0] != solve_sample.advantages[0]
        assert scoring_sample.reward == pytest.approx(scoring_row.reward)
        assert scoring_sample.confidence == pytest.approx(0.8)
        assert scoring_sample.accepted is True

    def test_joint_plan_updates_both_segments_from_their_own_advantages(self):
        solve_row, solve_row_2, scoring_row, scoring_row_2 = SegmentLossFixture().make_rows()
        builder = SegmentPolicySampleBuilder()
        solve_samples = [
            builder.from_row(solve_row, (-0.1, -0.2, -0.3)),
            builder.from_row(solve_row_2, (-0.1, -0.2, -0.3)),
        ]
        scoring_samples = [
            builder.from_row(scoring_row, (-0.3, -0.4)),
            builder.from_row(scoring_row_2, (-0.5, -0.6)),
        ]

        plan = SegmentUpdateAssembler().assemble(solve_samples, scoring_samples)

        assert plan.solve.effective_tokens == 6
        assert plan.scoring.effective_tokens == 4
        assert plan.scoring.loss != 0.0
        assert plan.joint.scoring_contribution != 0.0
        # Regression: a solve-only update would leave the scoring contribution 0.
        assert plan.joint.total != pytest.approx(plan.joint.solve_contribution)
        # Regression: sharing the solve advantage with the scoring rows changes
        # the scoring loss, so the independent-advantage plan must differ from it.
        mixed = [
            SegmentPolicySample(
                segment_type=sample.segment_type,
                old_logprobs=sample.old_logprobs,
                new_logprobs=sample.new_logprobs,
                advantages=(solve_row.advantage,) * len(sample.loss_mask),
                loss_mask=sample.loss_mask,
                reward=sample.reward,
                advantage=sample.advantage,
            )
            for sample in scoring_samples
        ]
        mixed_plan = SegmentUpdateAssembler().assemble(solve_samples, mixed)
        assert mixed_plan.scoring.loss != pytest.approx(plan.scoring.loss)

    def test_invalid_scoring_row_has_no_token_loss_but_stays_in_telemetry(self):
        solve = SegmentTrajectory(
            segment_type=SegmentType.SOLVE,
            question_group="q-1",
            source_rollout_id="q-1:0",
            prompt_ids=(1, 2),
            response_ids=(3, 4, 5),
            response_mask=(1, 1, 1),
            old_logprobs=(-0.1, -0.2, -0.3),
            weight_step=7,
        )
        scoring = SegmentTrajectory(
            segment_type=SegmentType.SCORING,
            question_group="q-1",
            source_rollout_id="q-1:0",
            prompt_ids=(10, 11),
            response_ids=(20, 21),
            response_mask=(1, 1),
            old_logprobs=(-0.4, -0.5),
            weight_step=7,
            prompt_hash="hash",
        )
        batch = SegmentTrainingRowBuilder().build(
            [
                SegmentSampleInput(
                    solve=solve,
                    scoring=scoring,
                    question="What is 3 + 4?",
                    solve_text="3 + 4 = 7</think><answer>7</answer>",
                    scoring_text="not a valid scoring output",
                    gold_answer="7",
                )
            ]
        )
        rows = GrpoAdvantageEstimator().compute(
            batch.solve_rows + batch.scoring_rows
        ).rows
        solve_sample = SegmentPolicySampleBuilder().from_row(
            rows[0], (-0.1, -0.2, -0.3)
        )
        scoring_sample = SegmentPolicySampleBuilder().from_row(
            rows[1], (-0.4, -0.5)
        )

        plan = SegmentUpdateAssembler().assemble([solve_sample], [scoring_sample])

        assert scoring_sample.loss_mask == (0, 0)
        assert scoring_sample.parse_failed is True
        assert plan.scoring.loss == 0.0
        assert plan.scoring.effective_tokens == 0
        assert plan.telemetry[1].rows == 1
        assert plan.telemetry[1].parse_failures == 1
        assert plan.telemetry[1].effective_tokens == 0
        assert plan.joint.total == pytest.approx(plan.solve.loss)

    def test_sample_builder_rejects_missing_old_logprobs_or_advantage(self):
        solve_row, _, _, _ = SegmentLossFixture().make_rows()

        with pytest.raises(ValueError, match="old logprobs"):
            SegmentPolicySampleBuilder().from_row(
                replace(
                    solve_row,
                    trajectory=replace(solve_row.trajectory, old_logprobs=None),
                ),
                (-0.1, -0.2, -0.3),
            )
        with pytest.raises(ValueError, match="advantage"):
            SegmentPolicySampleBuilder().from_row(
                replace(
                    solve_row,
                    diagnostics=replace(solve_row.diagnostics, advantage=None),
                ),
                (-0.1, -0.2, -0.3),
            )
        with pytest.raises(ValueError, match="new_logprobs"):
            SegmentPolicySampleBuilder().from_row(solve_row, (-0.1,))
