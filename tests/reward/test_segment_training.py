"""Independent solve and scoring training rows and their GRPO advantages."""

import math
import unittest

import pytest
from dataclasses import replace

from cygnus.reward.model import ParseStatus
from cygnus.reward.reflective import ScoringGateFailure
from cygnus.reward.scoring_arm import SegmentTrajectory, SegmentType
from cygnus.reward.segment_training import (
    GrpoAdvantageEstimator,
    SegmentSampleInput,
    SegmentTrainingRowBuilder,
)


SOLVE_VALID = "3 + 4 = 7</think><answer>7</answer>"
SOLVE_WRONG = "3 + 4 = 8</think><answer>8</answer>"
SOLVE_BAD_FORMAT = "the answer is 7"

PRODUCTION_PATH = "cygnus/reward/segment_training.py"

class FakeOutcomeJudge:
    """Deterministic correctness judge comparing the extracted answer to gold."""

    def is_correct(self, gold_answer, answer):
        return str(answer) == str(gold_answer)


class SegmentTrainingFixture:
    """Deterministic construction for this module's external-contract tests."""

    def scoring_text(self, confidence: float) -> str:
        return (
            "<analysis>\n"
            "1. Uncertain reasoning: no uncertain step.\n"
            "2. Calculation fidelity: the arithmetic is checked.\n"
            "3. Independent verification: a second method agrees.\n"
            "4. Answer alignment: the answer matches the question.\n"
            "</analysis>\n"
            f"<confidence>{confidence}</confidence>"
        )

    def make_trajectory(self, segment_type=SegmentType.SOLVE, **overrides):
        values = {
            "segment_type": segment_type,
            "question_group": "q-1",
            "source_rollout_id": "q-1:0",
            "prompt_ids": (1, 2),
            "response_ids": (3, 4, 5),
            "response_mask": (1, 1, 1),
            "old_logprobs": (-0.1, -0.2, -0.3),
            "weight_step": 7,
        }
        values.update(overrides)
        return SegmentTrajectory(**values)

    def make_scoring(self, source_rollout_id="q-1:0", **overrides):
        values = {
            "segment_type": SegmentType.SCORING,
            "question_group": "q-1",
            "source_rollout_id": source_rollout_id,
            "prompt_ids": (10, 11),
            "response_ids": (20, 21),
            "response_mask": (1, 1),
            "old_logprobs": (-0.4, -0.5),
            "weight_step": 7,
            "prompt_hash": "hash",
        }
        values.update(overrides)
        return SegmentTrajectory(**values)

    def make_sample(
        self,
        *,
        solve_text=SOLVE_VALID,
        scoring_response=None,
        gold_answer="7",
        source_rollout_id="q-1:0",
        scoring=None,
        scoring_text_value="auto",
    ):
        solve = SegmentTrainingFixture().make_trajectory(source_rollout_id=source_rollout_id)
        if scoring is None and scoring_response is not None:
            scoring = SegmentTrainingFixture().make_scoring(source_rollout_id=source_rollout_id)
        if scoring_text_value == "auto":
            scoring_text_value = scoring_response
        return SegmentSampleInput(
            solve=solve,
            scoring=scoring,
            question="What is 3 + 4?",
            solve_text=solve_text,
            scoring_text=scoring_text_value,
            gold_answer=gold_answer,
        )

    def builder(self):
        return SegmentTrainingRowBuilder(outcome_judge=FakeOutcomeJudge())


class TestSegmentTraining(unittest.TestCase):
    def test_solve_row_keeps_format_gate_correctness_and_paper_reward_shape(self):
        sample = SegmentTrainingFixture().make_sample(scoring_response=SegmentTrainingFixture().scoring_text(0.8))

        batch = SegmentTrainingFixture().builder().build([sample])

        (solve,) = batch.solve_rows
        assert solve.segment_type is SegmentType.SOLVE
        assert solve.reward == pytest.approx(0.5 + 0.5 * 1 + 0.5 * 0.96)
        assert solve.diagnostics.outcome == 1
        assert solve.diagnostics.accepted is True
        assert solve.diagnostics.confidence == pytest.approx(0.8)
        assert solve.loss_mask == (1, 1, 1)
        assert solve.effective_tokens == 3

    def test_solve_row_format_failure_zeroes_the_paper_reward(self):
        sample = SegmentTrainingFixture().make_sample(
            solve_text=SOLVE_BAD_FORMAT, scoring_response=SegmentTrainingFixture().scoring_text(0.8)
        )

        batch = SegmentTrainingFixture().builder().build([sample])

        (solve,) = batch.solve_rows
        assert solve.reward == 0.0
        assert solve.diagnostics.outcome == 0
        assert solve.diagnostics.accepted is False

    def test_truncated_solve_row_keeps_its_response_mask_and_truncation_audit(self):
        solve = SegmentTrainingFixture().make_trajectory(truncated=True)
        sample = SegmentSampleInput(
            solve=solve,
            scoring=SegmentTrainingFixture().make_scoring(),
            question="What is 3 + 4?",
            solve_text=SOLVE_VALID,
            scoring_text=SegmentTrainingFixture().scoring_text(0.8),
            gold_answer="7",
        )

        batch = SegmentTrainingFixture().builder().build([sample])

        (solve_row,) = batch.solve_rows
        assert solve_row.loss_mask == solve.response_mask == (1, 1, 1)
        assert solve_row.effective_tokens == 3
        assert solve_row.diagnostics.truncated is True

    def test_scoring_row_reuses_the_solve_outcome_and_pure_brier_reward(self):
        correct = SegmentTrainingFixture().builder().build(
            [SegmentTrainingFixture().make_sample(scoring_response=SegmentTrainingFixture().scoring_text(0.8))]
        )
        wrong = SegmentTrainingFixture().builder().build(
            [
                SegmentTrainingFixture().make_sample(
                    solve_text=SOLVE_WRONG,
                    scoring_response=SegmentTrainingFixture().scoring_text(0.2),
                )
            ]
        )

        correct_scoring = correct.scoring_rows[0]
        wrong_scoring = wrong.scoring_rows[0]
        assert correct_scoring.reward == pytest.approx(1.0 - (1 - 0.8) ** 2)
        assert wrong_scoring.reward == pytest.approx(1.0 - (0 - 0.2) ** 2)
        assert correct_scoring.diagnostics.outcome == 1
        assert wrong_scoring.diagnostics.outcome == 0
        assert correct_scoring.diagnostics.parse_status is ParseStatus.SUCCESS
        assert correct_scoring.diagnostics.accepted is True
        assert correct_scoring.loss_mask == (1, 1)

    def test_scoring_row_does_not_depend_on_the_gold_answer(self):
        with_gold = SegmentTrainingFixture().make_sample(scoring_response=SegmentTrainingFixture().scoring_text(0.8), gold_answer="7")
        other_gold = SegmentTrainingFixture().make_sample(
            scoring_response=SegmentTrainingFixture().scoring_text(0.8), gold_answer="999"
        )

        first = SegmentTrainingFixture().builder().build([with_gold])
        second = SegmentTrainingFixture().builder().build([other_gold])

        assert first.scoring_rows[0].trajectory == second.scoring_rows[0].trajectory
        assert first.scoring_rows[0].reward == pytest.approx(0.96)
        assert second.scoring_rows[0].reward == pytest.approx(0.36)
        assert first.solve_rows[0].diagnostics.outcome == 1
        assert second.solve_rows[0].diagnostics.outcome == 0

    def test_invalid_and_truncated_scoring_rows_get_zero_reward_and_zero_loss_mask(self):
        invalid = SegmentTrainingFixture().builder().build(
            [SegmentTrainingFixture().make_sample(scoring_response="no protocol here")]
        )
        truncated_scoring = SegmentTrainingFixture().make_scoring(truncated=True, response_mask=(0, 0))
        truncated = SegmentTrainingFixture().builder().build(
            [
                SegmentTrainingFixture().make_sample(
                    scoring=truncated_scoring,
                    scoring_response=SegmentTrainingFixture().scoring_text(0.8),
                )
            ]
        )

        invalid_row = invalid.scoring_rows[0]
        assert invalid_row.reward == 0.0
        assert invalid_row.loss_mask == (0, 0)
        assert invalid_row.effective_tokens == 0
        assert invalid_row.diagnostics.accepted is False
        assert invalid_row.diagnostics.parse_status is ParseStatus.FAILED
        assert invalid_row.diagnostics.failure_reason is (
            ScoringGateFailure.MISSING_ANALYSIS
        )
        truncated_row = truncated.scoring_rows[0]
        assert truncated_row.reward == 0.0
        assert truncated_row.loss_mask == (0, 0)
        assert truncated_row.diagnostics.failure_reason is ScoringGateFailure.TRUNCATED
        assert truncated_row.diagnostics.truncated is True
        # The solve row gets no imputed confidence: its Brier term is zero.
        assert invalid.solve_rows[0].diagnostics.confidence is None
        assert invalid.solve_rows[0].reward == pytest.approx(0.5 + 0.5 * 1)

    def test_invalid_scoring_rows_stay_in_group_statistics_and_diagnostics(self):
        samples = [
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:0",
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:1",
                scoring_response="no protocol here",
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:2",
                scoring=SegmentTrainingFixture().make_scoring(
                    source_rollout_id="q-1:2", truncated=True, response_mask=(0, 0)
                ),
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
        ]
        batch = SegmentTrainingFixture().builder().build(samples)

        result = GrpoAdvantageEstimator().compute(batch.scoring_rows)

        (group,) = result.groups
        assert group.segment_type is SegmentType.SCORING
        assert group.total == 3
        assert group.accepted == 1
        assert group.parse_failures == 1
        assert group.truncated == 1
        assert group.unique_confidences == 1
        assert group.effective_tokens == 2
        rewards = [row.reward for row in result.rows]
        assert rewards == pytest.approx([0.96, 0.0, 0.0])
        mean = 0.96 / 3
        assert [row.diagnostics.advantage for row in result.rows] == pytest.approx(
            [0.96 - mean, -mean, -mean]
        )
        assert group.nonzero_advantage_proportion == pytest.approx(1.0)

    def test_solve_and_scoring_rows_of_one_question_get_independent_advantages(self):
        samples = [
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:0",
                solve_text=SOLVE_VALID,
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:1",
                solve_text=SOLVE_WRONG,
                scoring_response=SegmentTrainingFixture().scoring_text(0.2),
            ),
        ]
        batch = SegmentTrainingFixture().builder().build(samples)
        rows = batch.solve_rows + batch.scoring_rows

        result = GrpoAdvantageEstimator().compute(rows)

        solve_rows = result.rows[:2]
        scoring_rows = result.rows[2:]
        assert [row.segment_type for row in solve_rows] == [
            SegmentType.SOLVE,
            SegmentType.SOLVE,
        ]
        assert [row.segment_type for row in scoring_rows] == [
            SegmentType.SCORING,
            SegmentType.SCORING,
        ]
        solve_mean = sum(row.reward for row in solve_rows) / 2
        scoring_mean = sum(row.reward for row in scoring_rows) / 2
        assert [row.diagnostics.advantage for row in solve_rows] == pytest.approx(
            [row.reward - solve_mean for row in solve_rows]
        )
        assert [row.diagnostics.advantage for row in scoring_rows] == pytest.approx(
            [row.reward - scoring_mean for row in scoring_rows]
        )
        # The two reward scales differ, so the two advantage sets must differ too.
        assert solve_rows[0].diagnostics.advantage != pytest.approx(
            scoring_rows[0].diagnostics.advantage
        )
        assert [(group.segment_type, group.total) for group in result.groups] == [
            (SegmentType.SOLVE, 2),
            (SegmentType.SCORING, 2),
        ]

    def test_mixed_uid_group_is_rejected_instead_of_mixing_advantages(self):
        solve = SegmentTrainingFixture().builder().build([SegmentTrainingFixture().make_sample(scoring_response=SegmentTrainingFixture().scoring_text(0.8))])
        scoring = solve.scoring_rows
        mixed_solve = replace(solve.solve_rows[0], group_uid="q-1")
        mixed_scoring = replace(scoring[0], group_uid="q-1")

        with pytest.raises(ValueError, match="mixes segment types"):
            GrpoAdvantageEstimator().compute([mixed_solve, mixed_scoring])

    def test_identical_rewards_give_zero_advantage_not_nan(self):
        samples = [
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:0",
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:1",
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
        ]
        batch = SegmentTrainingFixture().builder().build(samples)

        result = GrpoAdvantageEstimator().compute(batch.scoring_rows)

        assert [row.diagnostics.advantage for row in result.rows] == [0.0, 0.0]
        assert all(math.isfinite(row.diagnostics.advantage) for row in result.rows)
        (group,) = result.groups
        assert group.nonzero_advantage_proportion == 0.0
        assert group.advantage_mean == 0.0

    def test_empty_group_and_missing_pair_have_explicit_advantages(self):
        empty = GrpoAdvantageEstimator().compute([])
        assert empty.rows == ()
        assert empty.groups == ()

        single = SegmentTrainingFixture().builder().build([SegmentTrainingFixture().make_sample(scoring_response=SegmentTrainingFixture().scoring_text(0.8))])
        result = GrpoAdvantageEstimator().compute(single.scoring_rows)
        assert result.rows[0].diagnostics.advantage == 0.0
        assert result.groups[0].nonzero_advantage_proportion == 0.0

    def test_empty_valid_segment_has_zero_effective_tokens_and_no_nan(self):
        empty_scoring = SegmentTrainingFixture().make_scoring(
            response_ids=(), response_mask=(), old_logprobs=()
        )
        sample = SegmentTrainingFixture().make_sample(
            scoring=empty_scoring,
            scoring_response="",
        )

        batch = SegmentTrainingFixture().builder().build([sample])
        result = GrpoAdvantageEstimator().compute(batch.scoring_rows)

        row = result.rows[0]
        assert row.effective_tokens == 0
        assert row.reward == 0.0
        assert row.diagnostics.advantage == 0.0
        assert math.isfinite(row.diagnostics.advantage)

    def test_missing_scoring_pair_is_recorded_and_not_fabricated(self):
        sample = SegmentTrainingFixture().make_sample(scoring=None, scoring_response=None)

        batch = SegmentTrainingFixture().builder().build([sample])

        assert len(batch.solve_rows) == 1
        assert batch.scoring_rows == ()
        assert batch.missing_pairs == ("q-1:0",)
        solve = batch.solve_rows[0]
        assert solve.diagnostics.confidence is None
        assert solve.reward == pytest.approx(0.5 + 0.5 * 1)

    def test_scoring_trajectory_without_text_or_mismatched_pair_is_rejected(self):
        with pytest.raises(ValueError, match="scoring_text"):
            SegmentTrainingFixture().make_sample(scoring=SegmentTrainingFixture().make_scoring(), scoring_response=None)
        with pytest.raises(ValueError, match="scoring_text"):
            SegmentTrainingFixture().make_sample(scoring=None, scoring_response=None, scoring_text_value="x")
        with pytest.raises(ValueError, match="question_group"):
            SegmentSampleInput(
                solve=SegmentTrainingFixture().make_trajectory(),
                scoring=SegmentTrainingFixture().make_scoring(question_group="q-2"),
                question="What is 3 + 4?",
                solve_text=SOLVE_VALID,
                scoring_text=SegmentTrainingFixture().scoring_text(0.8),
                gold_answer="7",
            )

    def test_telemetry_reports_per_segment_reward_advantage_tokens_and_diversity(self):
        samples = [
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:0",
                scoring_response=SegmentTrainingFixture().scoring_text(0.8),
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:1",
                scoring_response=SegmentTrainingFixture().scoring_text(0.4),
            ),
            SegmentTrainingFixture().make_sample(
                source_rollout_id="q-1:2",
                scoring_response="bad",
            ),
        ]
        batch = SegmentTrainingFixture().builder().build(samples)

        result = GrpoAdvantageEstimator().compute(batch.scoring_rows)

        (group,) = result.groups
        assert group.uid == "q-1:scoring"
        assert group.question_group == "q-1"
        assert group.total == 3
        assert group.effective_tokens == 4
        assert group.unique_confidences == 2
        assert group.reward_mean == pytest.approx((0.96 + 0.64 + 0.0) / 3)
        assert group.advantage_mean == pytest.approx(0.0)
        assert group.nonzero_advantage_proportion == pytest.approx(1.0)
        assert group.parse_failures == 1
        assert group.truncated == 0
        assert group.accepted == 2
