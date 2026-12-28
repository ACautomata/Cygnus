"""公共 health confidence 分析 seam 的手算验收。"""

import json
from dataclasses import replace

import pytest

from cygnus.adapters.health_audit import HealthRolloutAudit
from cygnus.adapters.health_confidence import HealthConfidenceAnalysis
from cygnus.reward.calibration import Calibrator

from cygnus.health.confidence import HealthConfidenceAnalysis as InnerAnalysis
import unittest


class ConfidenceAuditFixture:
    """构造 #26 记录，不引入另一种持久化格式。"""

    def build(self, audit, confidence, outcome):
        return replace(
            audit,
            confidence_initial=confidence,
            confidence_scored=confidence,
            confidence_final=confidence,
            outcome_train=outcome,
        )


class TestHealthConfidence(unittest.TestCase):
    def _fixture_health_audits(self):
        base = HealthRolloutAudit.from_row(
            {
                "schema_version": 1,
                "run_name": "fixture",
                "source_revision": "fixture",
                "health_step": 10,
                "slice_index": 0,
                "source_index": 0,
                "question_hash": "q0",
                "question_ref": "sha256:q0",
                "rollout_index": 0,
                "rollout_id": "health-0:0",
                "generation_status": "completed",
                "solve_text_ref": "sha256:solve",
                "solve_token_count": 100,
                "solve_finish_reason": "stop",
                "solve_weight_step": 10,
                "scoring_text_ref": "sha256:scoring",
                "scoring_token_count": 20,
                "scoring_finish_reason": "stop",
                "scoring_weight_step": 10,
                "reask_text_ref": "sha256:reask",
                "reask_token_count": 0,
                "reask_finish_reason": None,
                "reask_weight_step": None,
                "reask_used": False,
                "answer_reask_used": False,
                "candidate_answer": "2",
                "gold_answer_ref": "sha256:gold",
                "gold_answer_hash": "gold",
                "format_valid": True,
                "outcome_train": 0,
                "confidence_initial": 0.1,
                "confidence_scored": 0.1,
                "confidence_final": 0.1,
                "parse_status": "success",
                "scoring_parse_status": "success",
                "brier_term": 0.99,
                "reward": 1.495,
                "error_type": None,
                "error_stage": None,
                "error_message": None,
            }
        )
        fixture = ConfidenceAuditFixture()
        return [
            replace(
                fixture.build(base, confidence, outcome),
                rollout_index=index,
                rollout_id=f"health-0:{index}",
            )
            for index, (confidence, outcome) in enumerate(
                [(0.1, 0), (0.5, 1), (0.5, 0), (0.9, 1)]
            )
        ]

    def test_cross_outcome_ties_use_half_credit_and_no_extra_factor_two(self):
        health_audits = self._fixture_health_audits()
        analysis = HealthConfidenceAnalysis().analyze(health_audits)

        assert analysis.record_count == 4
        assert analysis.response_level.response_count == 4
        assert analysis.response_level.positive_count == 2
        assert analysis.response_level.negative_count == 2
        assert analysis.response_level.distinct_confidence_count == 3
        assert analysis.response_level.duplicate_confidence_rollout_count == 2
        assert analysis.response_level.duplicate_confidence_rollout_proportion == 0.5
        assert analysis.response_level.cross_outcome_tied_pair_count == 1
        assert analysis.response_level.cross_outcome_pair_count == 4
        assert analysis.response_level.cross_outcome_tied_pair_proportion == 0.25
        assert analysis.response_level.concordant_pair_count == 3
        assert analysis.response_level.discordant_pair_count == 0
        assert analysis.response_level.conditional_ranking_sensitivity == 1.0
        assert analysis.response_level.auroc == pytest.approx(0.875)
        assert analysis.response_level.auroc == Calibrator().auroc(
            [audit.confidence_final for audit in health_audits],
            [audit.outcome_train for audit in health_audits],
        )
        assert "does not replace" in analysis.response_level.conditional_definition

    def test_histogram_and_ecdf_are_grouped_by_outcome(self):
        health_audits = self._fixture_health_audits()
        distributions = HealthConfidenceAnalysis().analyze(health_audits).distributions

        assert distributions.correct.rollout_count == 2
        assert distributions.correct.confidence_count == 2
        assert distributions.correct.missing_confidence_count == 0
        assert distributions.correct.histogram["0.5-0.6"] == 1
        assert distributions.correct.histogram["0.9-1.0"] == 1
        assert distributions.incorrect.rollout_count == 2
        assert distributions.incorrect.histogram["0.1-0.2"] == 1
        assert distributions.incorrect.histogram["0.5-0.6"] == 1
        assert [
            (point.confidence, point.count, point.proportion)
            for point in distributions.correct.ecdf
        ] == [
            (0.5, 1, 0.5),
            (0.9, 2, 1.0),
        ]
        assert [
            (point.confidence, point.count, point.proportion)
            for point in distributions.incorrect.ecdf
        ] == [
            (0.1, 1, 0.5),
            (0.5, 2, 1.0),
        ]

    def test_empty_and_single_class_ranking_are_explicitly_undefined(self):
        for outcomes in [[], [1, 1], [0, 0]]:
            with self.subTest(outcomes=outcomes):
                health_audits = self._fixture_health_audits()
                records = [
                    replace(record, outcome_train=outcome)
                    for record, outcome in zip(health_audits, outcomes)
                ]

                analysis = HealthConfidenceAnalysis().analyze(records)

                assert analysis.response_level.auroc is None
                assert analysis.response_level.cross_outcome_pair_count == 0
                assert analysis.response_level.cross_outcome_tied_pair_proportion is None
                assert analysis.response_level.conditional_ranking_sensitivity is None
                assert analysis.response_level.status == (
                    "empty" if not outcomes else "single_class"
                )

    def test_all_tied_cross_outcome_pairs_have_no_conditional_ranking(self):
        health_audits = self._fixture_health_audits()
        records = [replace(record, confidence_final=0.5) for record in health_audits]

        ranking = HealthConfidenceAnalysis().analyze(records).response_level

        assert ranking.auroc == 0.5
        assert ranking.cross_outcome_tied_pair_proportion == 1.0
        assert ranking.conditional_ranking_sensitivity is None

    def test_question_level_statistics_are_explicitly_supplementary(self):
        health_audits = self._fixture_health_audits()
        records = health_audits + [
            replace(
                health_audits[0],
                question_hash="q1",
                slice_index=1,
                rollout_index=0,
                rollout_id="health-1:0",
                outcome_train=1,
            ),
            replace(
                health_audits[3],
                question_hash="q1",
                slice_index=1,
                rollout_index=1,
                rollout_id="health-1:1",
            ),
        ]
        # q0: confidence .1,.5,.5,.9, mean outcome .5.
        # q1: confidence .1,.9, mean outcome 1; mean confidence ties q0.

        analysis = HealthConfidenceAnalysis().analyze(records)

        assert analysis.question_supplement.question_count == 2
        assert analysis.question_supplement.granularity == "question_mean_outcome"
        assert analysis.question_supplement.auroc == 0.5
        assert analysis.question_supplement.is_response_level_auroc is False
        assert analysis.response_level.auroc == 0.75

    def test_paired_checkpoints_report_all_transition_and_missing_identities(self):
        health_audits = self._fixture_health_audits()
        before = [
            replace(health_audits[0], outcome_train=0),
            replace(health_audits[1], outcome_train=1),
            replace(
                health_audits[0],
                question_hash="q1",
                rollout_index=0,
                rollout_id="health-1:0",
                outcome_train=0,
            ),
            replace(
                health_audits[1],
                question_hash="q1",
                rollout_index=1,
                rollout_id="health-1:1",
                outcome_train=0,
            ),
        ]
        after = [
            replace(before[0], health_step=20, outcome_train=1),
            replace(before[1], health_step=20, outcome_train=0),
            replace(before[2], health_step=20, outcome_train=0),
            replace(
                health_audits[0],
                health_step=20,
                question_hash="q2",
                rollout_index=0,
                rollout_id="health-2:0",
                outcome_train=1,
            ),
        ]

        result = HealthConfidenceAnalysis().compare(before, after)

        assert result.pair_key == "(question_hash, rollout_index)"
        assert result.before_count == result.after_count == 4
        assert result.paired_count == 3
        assert [item.identity.as_tuple() for item in result.gained] == [("q0", 0)]
        assert [item.identity.as_tuple() for item in result.lost] == [("q0", 1)]
        assert [item.identity.as_tuple() for item in result.unchanged] == [("q1", 0)]
        assert [
            (*item.identity.as_tuple(), item.missing_from) for item in result.missing
        ] == [
            ("q1", 1, "after"),
            ("q2", 0, "before"),
        ]
        assert result.counts == {
            "gained": 1,
            "lost": 1,
            "unchanged": 1,
            "missing": 2,
        }
        assert result.missing[0].present_outcome == 0
        assert result.missing[1].present_outcome == 1

    def test_gained_and_lost_are_decomposed_with_bucket_counts(self):
        health_audits = self._fixture_health_audits()
        before = [
            replace(
                health_audits[0],
                outcome_train=0,
                solve_token_count=255,
                format_valid=False,
                parse_status="imputed",
                reask_used=True,
                solve_finish_reason="length",
                scoring_finish_reason="stop",
            ),
            replace(
                health_audits[1],
                outcome_train=1,
                solve_token_count=512,
                format_valid=True,
                parse_status="success",
                reask_used=False,
                solve_finish_reason="stop",
                scoring_finish_reason="length",
            ),
        ]
        after = [
            replace(
                before[0],
                health_step=20,
                outcome_train=1,
                solve_token_count=256,
                format_valid=True,
                parse_status="reasked_success",
                reask_used=True,
                solve_finish_reason="stop",
                scoring_finish_reason="length",
            ),
            replace(
                before[1],
                health_step=20,
                outcome_train=0,
                solve_token_count=4096,
                format_valid=False,
                parse_status="failed",
                reask_used=True,
                solve_finish_reason="length",
                scoring_finish_reason="stop",
            ),
        ]

        result = HealthConfidenceAnalysis().compare(before, after).as_row()

        assert result["gained"][0]["decomposition"]["before"]["format"] == {
            "identity": ("q0", 0),
            "value": False,
            "count": 1,
        }
        assert result["gained"][0]["decomposition"]["after"]["parse"] == {
            "identity": ("q0", 0),
            "value": "reasked_success",
            "count": 1,
        }
        assert result["lost"][0]["decomposition"]["after"]["reask"] == {
            "identity": ("q0", 1),
            "value": True,
            "count": 1,
        }
        assert result["lost"][0]["decomposition"]["after"]["solve_finish_reason"] == {
            "identity": ("q0", 1),
            "value": "length",
            "count": 1,
        }
        assert result["lost"][0]["decomposition"]["before"]["scoring_finish_reason"] == {
            "identity": ("q0", 1),
            "value": "length",
            "count": 1,
        }
        assert result["gained"][0]["decomposition"]["before"]["solve_length_bucket"] == {
            "identity": ("q0", 0),
            "value": "0-255",
            "count": 1,
        }
        assert result["gained"][0]["decomposition"]["after"]["solve_length_bucket"] == {
            "identity": ("q0", 0),
            "value": "256-511",
            "count": 1,
        }
        assert result["gained"][0]["decomposition"]["before"]["solve_token_count"] == 255
        assert result["gained"][0]["decomposition"]["after"]["solve_token_count"] == 256
        assert result["lost"][0]["decomposition"]["after"]["solve_token_count"] == 4096

    def test_reask_comparison_preserves_final_health_confidence_semantics(self):
        health_audits = self._fixture_health_audits()
        records = [
            replace(
                health_audits[0],
                outcome_train=0,
                confidence_initial=0.9,
                confidence_scored=0.1,
                confidence_final=0.1,
                reask_used=True,
            ),
            replace(
                health_audits[1],
                outcome_train=1,
                confidence_initial=0.1,
                confidence_scored=0.9,
                confidence_final=0.9,
                reask_used=True,
            ),
        ]

        result = HealthConfidenceAnalysis().analyze(records).reask_comparison

        assert result.initial.auroc == 0.0
        assert result.scored.auroc == 1.0
        assert result.final.auroc == 1.0
        assert result.reasked_count == 2
        assert result.confidence_changed_count == 2
        assert result.ranking_changed_initial_to_final is True
        assert result.ranking_changed_initial_to_scored is True
        assert result.changed_identities == (("q0", 0), ("q0", 1))
        assert result.final_semantics == "final_after_existing_group_imputation"
        assert result.scored_semantics == "after_confidence_reask_before_group_imputation"
        assert result.initial_semantics == "first_scoring_parse_before_reask"
        assert result.replaces_final_health_confidence is False

    def test_public_reports_serialize_without_losing_nulls_or_identities(self):
        health_audits = self._fixture_health_audits()
        single = HealthConfidenceAnalysis().analyze(health_audits).as_row()
        paired = (
            HealthConfidenceAnalysis()
            .compare([health_audits[0]], [replace(health_audits[0], outcome_train=1)])
            .as_row()
        )

        assert single["response_level"]["auroc"] == 0.875
        assert single["distributions"]["correct"]["ecdf"][0] == {
            "confidence": 0.5,
            "count": 1,
            "proportion": 0.5,
        }
        assert paired["gained"][0]["identity"] == {
            "question_hash": "q0",
            "rollout_index": 0,
        }
        assert (
            paired["decompositions"]["gained"]["after"]["solve_length_bucket"]["0-255"] == 1
        )
        json.dumps(single)
        json.dumps(paired)

    def test_empty_confidence_distributions_and_comparison_remain_serializable(self):
        analysis = HealthConfidenceAnalysis().analyze([]).as_row()
        paired = HealthConfidenceAnalysis().compare([], []).as_row()

        assert analysis["distributions"]["correct"]["ecdf"] == []
        assert analysis["distributions"]["correct"]["rollout_count"] == 0
        assert analysis["response_level"]["auroc"] is None
        assert analysis["reask_comparison"]["final"]["status"] == "empty"
        assert paired["counts"] == {
            "gained": 0,
            "lost": 0,
            "unchanged": 0,
            "missing": 0,
        }

    def test_duplicate_pair_keys_are_rejected(self):
        health_audits = self._fixture_health_audits()
        with pytest.raises(ValueError, match="duplicate checkpoint rollout identity"):
            HealthConfidenceAnalysis().compare([health_audits[0], health_audits[0]], [])

    def test_question_binary_auroc_is_separate_from_mean_outcome_auroc(self):
        health_audits = self._fixture_health_audits()
        records = [
            replace(
                health_audits[0],
                question_hash="q_correct",
                outcome_train=1,
                confidence_final=0.9,
            ),
            replace(
                health_audits[1],
                question_hash="q_incorrect",
                outcome_train=0,
                confidence_final=0.1,
            ),
        ]

        result = HealthConfidenceAnalysis().analyze(records).question_supplement

        assert result.binary_outcome_auroc == 1.0
        assert result.mean_outcome_auroc == 1.0
        assert result.binary_outcome_question_count == 2
        assert result.auroc == result.mean_outcome_auroc

    def test_moved_inner_confidence_api_preserves_known_result(self):
        health_audits = self._fixture_health_audits()
        result = InnerAnalysis().analyze(health_audits).as_row()
        compatibility_result = HealthConfidenceAnalysis().analyze(health_audits).as_row()

        assert compatibility_result == result
        assert result["record_count"] == 4
        assert result["response_level"]["auroc"] == 0.875
        assert result["response_level"]["cross_outcome_tied_pair_count"] == 1
        assert result["question_supplement"]["question_count"] == 1
