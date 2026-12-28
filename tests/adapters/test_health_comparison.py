"""Public offline comparison of training and upstream evaluation labels."""

import json

import pytest

from cygnus.adapters.health_audit import (
    HEALTH_AUDIT_SCHEMA_VERSION,
    HealthAuditPayload,
    HealthAuditWriter,
    HealthRolloutAudit,
)
from cygnus.adapters.health_comparison import HealthUpstreamComparison

from cygnus.cli import main
import asyncio
from tests.adapters.test_health import HealthRunnerHarness
import unittest
import tempfile
from pathlib import Path
import contextlib
import io
from types import SimpleNamespace


class HealthComparisonScenario:
    def save_rollout(
        self,
        writer,
        *,
        slice_index=0,
        rollout_index=0,
        question="What is 1 + 1?",
        gold="2",
        solve="<answer>2</answer>",
        outcome_train=0,
        format_valid=False,
        confidence=0.5,
        confidence_scored="use confidence",
        parse_status="success",
    ):
        if confidence_scored == "use confidence":
            confidence_scored = confidence
        question_payload = HealthAuditPayload.create(question)
        gold_payload = HealthAuditPayload.create(gold)
        solve_payload = HealthAuditPayload.create(solve)
        scoring_payload = HealthAuditPayload.create(
            f"<confidence>{confidence_scored}</confidence>"
            if confidence_scored is not None
            else "unparsable"
        )
        writer.append(
            10,
            HealthRolloutAudit(
                schema_version=HEALTH_AUDIT_SCHEMA_VERSION,
                run_name="fixture-run",
                source_revision="fixture-revision",
                health_step=10,
                slice_index=slice_index,
                source_index=slice_index,
                question_hash=question_payload.ref.removeprefix("sha256:"),
                question_ref=question_payload.ref,
                rollout_index=rollout_index,
                rollout_id=f"health-{slice_index}:{rollout_index}",
                generation_status="completed",
                solve_text_ref=solve_payload.ref,
                solve_token_count=3,
                solve_finish_reason="stop",
                solve_weight_step=10,
                scoring_text_ref=scoring_payload.ref,
                scoring_token_count=0,
                scoring_finish_reason="stop",
                scoring_weight_step=10,
                reask_text_ref=HealthAuditPayload.create("").ref,
                reask_token_count=0,
                reask_finish_reason=None,
                reask_weight_step=None,
                reask_used=False,
                answer_reask_used=False,
                candidate_answer="2",
                gold_answer_ref=gold_payload.ref,
                gold_answer_hash=gold_payload.ref.removeprefix("sha256:"),
                format_valid=format_valid,
                outcome_train=outcome_train,
                confidence_initial=confidence_scored,
                confidence_scored=confidence_scored,
                confidence_final=confidence,
                parse_status=parse_status,
                scoring_parse_status=parse_status,
                brier_term=0.0,
                reward=0.0,
                error_type=None,
                error_stage=None,
                error_message=None,
                payloads=(
                    question_payload,
                    gold_payload,
                    solve_payload,
                    scoring_payload,
                    HealthAuditPayload.create(""),
                ),
            ),
        )


scenario = HealthComparisonScenario()


class StreamCapture:
    """Capture Python-level stdout and stderr for TestCase assertions."""

    def __init__(self):
        self.out_buffer = io.StringIO()
        self.err_buffer = io.StringIO()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(self.out_buffer))
        self._stack.enter_context(contextlib.redirect_stderr(self.err_buffer))

    def close(self):
        self._stack.close()

    def readouterr(self):
        out = self.out_buffer.getvalue()
        err = self.err_buffer.getvalue()
        self.out_buffer.seek(0)
        self.out_buffer.truncate(0)
        self.err_buffer.seek(0)
        self.err_buffer.truncate(0)
        return SimpleNamespace(out=out, err=err)


class TestHealthComparison(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def _capsys(self):
        cap = StreamCapture()
        self.addCleanup(cap.close)
        return cap

    def test_invalid_format_does_not_prevent_upstream_correctness(self):
        tmp_path = self._tmp_path()
        audit_path = tmp_path / "health_rollouts.jsonl"
        scenario.save_rollout(HealthAuditWriter(tmp_path), outcome_train=0)

        report = HealthUpstreamComparison().compare(
            audit_path=audit_path, step=10, train_questions=[]
        )

        assert report.full.record_count == 1
        assert report.full.label_flips.train_to_upstream == 1
        assert report.full.label_flips.upstream_to_train == 0
        assert report.full.label_flips.total == 1
        assert report.full.label_flips.format_invalid_corrected == 1
        comparison = report.full.records[0]
        assert comparison.outcome_train == 0
        assert comparison.math_verify_outcome == 1
        assert comparison.outcome_upstream == 1
        assert comparison.exact_match_fallback_accepted is False
        assert report.answer_reask.executed is False
        assert report.answer_reask.status == "not_executed_in_health"
        assert report.format_valid is not None
        assert report.format_valid.record_count == 0
        assert (
            report.format_valid.metrics["group_imputed"]["train"].effective_sample_count
            == 0
        )

    def test_exact_match_fallback_is_visible_after_math_verify_rejects(self):
        tmp_path = self._tmp_path()
        audit_path = tmp_path / "health_rollouts.jsonl"
        scenario.save_rollout(
            HealthAuditWriter(tmp_path),
            gold="The Answer",
            solve="<think>done</think><answer>answer</answer>",
            outcome_train=0,
            format_valid=True,
        )

        report = HealthUpstreamComparison().compare(
            audit_path=audit_path, step=10, train_questions=[]
        )

        comparison = report.full.records[0]
        assert comparison.math_verify_outcome == 0
        assert comparison.exact_match_fallback_accepted is True
        assert comparison.outcome_upstream == 1
        assert comparison.outcome_train == 0
        assert report.full.label_flips.total == 1
        assert report.full.label_flips.format_invalid_corrected == 0
        assert report.format_valid.record_count == 1
        assert (
            report.format_valid.metrics["group_imputed"]["upstream"].effective_sample_count
            == 1
        )

    def test_full_and_question_deduplicated_views_keep_their_own_identities(self):
        tmp_path = self._tmp_path()
        writer = HealthAuditWriter(tmp_path)
        scenario.save_rollout(writer, slice_index=0, rollout_index=0, question="seen")
        scenario.save_rollout(
            writer,
            slice_index=0,
            rollout_index=1,
            question="seen",
            gold="4",
            solve="<answer>4</answer>",
        )
        scenario.save_rollout(
            writer,
            slice_index=1,
            rollout_index=0,
            question="unique",
            gold="4",
            solve="<answer>4</answer>",
        )
        scenario.save_rollout(
            writer,
            slice_index=1,
            rollout_index=1,
            question="unique",
            gold="5",
            solve="<answer>5</answer>",
        )

        report = HealthUpstreamComparison().compare(
            audit_path=tmp_path / "health_rollouts.jsonl",
            step=10,
            train_questions=["seen"],
        )
        row = report.as_row()

        assert report.full.record_count == 4
        assert report.deduplicated.record_count == 2
        assert report.deduplicated.held_out_test_executed is False
        assert report.deduplicated.selection == "excludes_health_train_question_overlap"
        assert report.full.excluded_question_count == 0
        assert report.full.excluded_questions == ()
        assert report.deduplicated.excluded_question_count == 1
        assert report.deduplicated.excluded_questions == (
            report.full.records[0].question_hash,
        )
        assert [record.question_hash for record in report.deduplicated.records] == [
            report.full.records[2].question_hash,
            report.full.records[2].question_hash,
        ]
        assert row["upstream_reference_revision"] == (
            "be2624b1753d738b9552df4dd6d50ac33b3668ee"
        )
        assert row["full"]["record_count"] == 4
        assert row["deduplicated"]["record_count"] == 2
        assert row["deduplicated"]["held_out_test_executed"] is False
        json.dumps(row)

    def test_calibration_views_keep_labels_and_confidence_protocols_separate(self):
        tmp_path = self._tmp_path()
        writer = HealthAuditWriter(tmp_path)
        scenario.save_rollout(
            writer,
            slice_index=0,
            rollout_index=0,
            gold="2",
            solve="<answer>2</answer>",
            confidence=0.25,
            confidence_scored=None,
            parse_status="imputed",
        )
        scenario.save_rollout(
            writer,
            slice_index=0,
            rollout_index=1,
            gold="4",
            solve="<answer>4</answer>",
            confidence=0.75,
        )
        scenario.save_rollout(
            writer,
            slice_index=1,
            rollout_index=0,
            question="unique",
            gold="The Answer",
            solve="<think>done</think><answer>answer</answer>",
            confidence=0.5,
            format_valid=True,
        )

        report = HealthUpstreamComparison().compare(
            audit_path=tmp_path / "health_rollouts.jsonl",
            step=10,
            train_questions=["What is 1 + 1?"],
        )

        views = report.full.metrics
        assert views["group_imputed"]["train"].as_row() == {
            "accuracy": 0.0,
            "auroc": None,
            "brier": (0.25**2 + 0.75**2 + 0.5**2) / 3,
            "ece": (0.25 + 0.75 + 0.5) / 3,
            "effective_sample_count": 3,
        }
        upstream = views["group_imputed"]["upstream"]
        assert upstream.accuracy == 1.0
        assert upstream.auroc is None
        assert upstream.brier == (0.75**2 + 0.25**2 + 0.5**2) / 3
        assert upstream.ece == pytest.approx((0.75 + 0.25 + 0.5) / 3)
        assert upstream.effective_sample_count == 3
        zero_train = views["parse_failure_zero"]["train"]
        assert zero_train.brier == (0.75**2 + 0.5**2) / 3
        assert zero_train.ece == pytest.approx((0.75 + 0.5) / 3)
        assert zero_train.effective_sample_count == 3
        assert report.full.parse_failure_zero_count == 1
        dedup = report.deduplicated.metrics["group_imputed"]
        assert dedup["train"].accuracy == 0.0
        assert dedup["upstream"].accuracy == 1.0
        assert dedup["train"].effective_sample_count == 1
        assert report.deduplicated.metrics["parse_failure_zero"]["train"].accuracy == 0.0
        assert "group_imputed" in report.as_row()["full"]["metrics"]

    def test_report_marks_answer_reask_and_other_protocol_differences(self):
        tmp_path = self._tmp_path()
        scenario.save_rollout(HealthAuditWriter(tmp_path))

        report = HealthUpstreamComparison().compare(
            audit_path=tmp_path / "health_rollouts.jsonl",
            step=10,
            train_questions=[],
        )

        assert report.answer_reask.as_row() == {
            "executed": False,
            "status": "not_executed_in_health",
            "applied_to_comparison_labels": False,
        }
        assert report.complete_upstream_protocol_reproduced is False
        differences = report.protocol_differences
        assert set(differences) >= {
            "dataset",
            "decoding",
            "rollouts",
            "confidence_source",
            "answer_reask",
        }
        assert all(difference["aligned"] is False for difference in differences.values())
        assert differences["answer_reask"]["health"] == "not_executed"
        assert "rubric scoring segment" in differences["confidence_source"]["health"]
        assert report.as_row()["protocol_differences"] == differences

    def test_cli_reads_only_saved_rollouts_and_train_question_jsonl(self):
        tmp_path = self._tmp_path()
        capsys = self._capsys()
        scenario.save_rollout(HealthAuditWriter(tmp_path), question="overlap")
        train_path = tmp_path / "train.jsonl"
        train_path.write_text(json.dumps({"question": "overlap"}) + "\n", encoding="utf-8")
        output_path = tmp_path / "comparison.json"

        code = main(
            ["audit", "health-protocols",
                "--audit",
                str(tmp_path / "health_rollouts.jsonl"),
                "--step",
                "10",
                "--train-questions",
                str(train_path),
                "--output",
                str(output_path),
            ]
        )

        assert code == 0
        assert capsys.readouterr().out == ""
        result = json.loads(output_path.read_text(encoding="utf-8"))
        assert result["full"]["record_count"] == 1
        assert result["deduplicated"]["record_count"] == 0
        assert result["deduplicated"]["excluded_question_count"] == 1
        assert result["answer_reask"]["status"] == "not_executed_in_health"
        assert result["complete_upstream_protocol_reproduced"] is False

    def test_report_consumes_the_existing_saved_health_runner_evidence(self):
        tmp_path = self._tmp_path()
        harness = HealthRunnerHarness()
        asyncio.run(harness.runner(audit_writer=HealthAuditWriter(tmp_path)).run(step=10))

        report = HealthUpstreamComparison().compare(
            audit_path=tmp_path / "health_rollouts.jsonl",
            step=10,
            train_questions=["q1"],
        )

        assert report.full.record_count == 4
        assert report.full.metrics["group_imputed"]["train"].accuracy == 0.5
        assert report.full.metrics["group_imputed"]["upstream"].accuracy == 0.5
        assert report.full.label_flips.total == 0
        assert report.deduplicated.record_count == 2
        assert report.deduplicated.metrics["group_imputed"]["train"].accuracy == 1.0
        assert report.deduplicated.excluded_question_count == 1
        assert report.full.metrics["group_imputed"]["train"].auroc == 1.0
        zero_view = report.full.metrics["parse_failure_zero"]["train"]
        assert zero_view.effective_sample_count == 4
        assert zero_view.auroc == 1.0
        assert zero_view.brier == pytest.approx(0.09)
        assert zero_view.ece == pytest.approx(0.25)

    def test_empty_deduplicated_subset_has_explicit_undefined_metrics(self):
        tmp_path = self._tmp_path()
        scenario.save_rollout(HealthAuditWriter(tmp_path), question="overlap")

        report = HealthUpstreamComparison().compare(
            audit_path=tmp_path / "health_rollouts.jsonl",
            step=10,
            train_questions=["overlap"],
        )

        assert report.deduplicated.record_count == 0
        assert report.deduplicated.metrics["group_imputed"]["train"].as_row() == {
            "accuracy": None,
            "auroc": None,
            "brier": None,
            "ece": None,
            "effective_sample_count": 0,
        }

    def test_question_content_hash_is_verified_before_deduplication(self):
        tmp_path = self._tmp_path()
        writer = HealthAuditWriter(tmp_path)
        scenario.save_rollout(writer, question="actual question")
        audit_path = tmp_path / "health_rollouts.jsonl"
        row = json.loads(audit_path.read_text(encoding="utf-8"))
        row["question_hash"] = "0" * 64
        audit_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match="question hash"):
            HealthUpstreamComparison().compare(
                audit_path=audit_path,
                step=10,
                train_questions=[],
            )

    def test_missing_per_sample_evidence_is_not_an_empty_comparison(self):
        tmp_path = self._tmp_path()
        with pytest.raises(ValueError, match="insufficient per-sample evidence"):
            HealthUpstreamComparison().compare(
                audit_path=tmp_path / "health_rollouts.jsonl",
                step=10,
                train_questions=[],
            )
