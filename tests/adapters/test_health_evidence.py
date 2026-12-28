"""Offline composition and CLI acceptance for ticket #29."""

import unittest
import tempfile
from pathlib import Path
import hashlib
import json

from cygnus.adapters.health_audit import HealthAuditReader, HealthAuditWriter
from cygnus.adapters.health_evidence import HealthEvidenceReportService
from cygnus.health.bootstrap import BootstrapConfig
from cygnus.cli import main
from tests.adapters.test_health_comparison import scenario

import pytest
from cygnus.adapters.health_comparison import (
    AnswerReaskStatus,
    ComparisonSubset,
    HealthComparisonReport,
    LabelFlipCounts,
)
from cygnus.adapters.health_evidence import HealthEvidenceComposer
from cygnus.health.comparison import RolloutLabelComparison


class ExtraLabelComparison:
    def compare(self, audit_path, step, train_questions, attempt_id=None):
        label = RolloutLabelComparison(
            rollout_id="health-extra:0",
            question_hash="extra-question",
            outcome_train=0,
            math_verify_outcome=0,
            outcome_upstream=0,
            exact_match_fallback_accepted=False,
        )
        subset = ComparisonSubset(
            record_count=1,
            records=(label,),
            label_flips=LabelFlipCounts(0, 0, 0, 0, 0, 0),
            excluded_question_count=0,
            excluded_questions=(),
            selection="all_saved_rollouts",
            metrics={},
            parse_failure_zero_count=0,
        )
        return HealthComparisonReport(
            upstream_reference_revision="fixture",
            full=subset,
            answer_reask=AnswerReaskStatus(False, "not_executed_in_health"),
            deduplicated=subset,
            protocol_differences={},
        )


class EvidenceCliFixture:
    """Saved audit-only fixture with no generator, model, or remote service."""

    def build(self, tmp_path):
        before_dir = tmp_path / "before"
        after_dir = tmp_path / "after"
        before = HealthAuditWriter(before_dir)
        after = HealthAuditWriter(after_dir)
        scenario.save_rollout(
            before,
            slice_index=0,
            rollout_index=0,
            question="q0",
            outcome_train=0,
            confidence=0.2,
        )
        scenario.save_rollout(
            before,
            slice_index=0,
            rollout_index=1,
            question="q0",
            outcome_train=1,
            confidence=0.8,
        )
        scenario.save_rollout(
            before,
            slice_index=1,
            rollout_index=0,
            question="q1",
            gold="4",
            solve="<answer>4</answer>",
            outcome_train=0,
            confidence=0.4,
        )
        scenario.save_rollout(
            after,
            slice_index=0,
            rollout_index=0,
            question="q0",
            outcome_train=1,
            confidence=0.4,
        )
        scenario.save_rollout(
            after,
            slice_index=1,
            rollout_index=0,
            question="q1",
            gold="4",
            solve="<answer>4</answer>",
            outcome_train=0,
            confidence=0.5,
        )
        train_path = tmp_path / "train.jsonl"
        train_path.write_text(json.dumps({"question": "q1"}) + "\n", encoding="utf-8")
        return before_dir, after_dir, train_path


class TestHealthEvidence(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_cli_composes_labels_confidence_pairing_bootstrap_and_history(self):
        tmp_path = self._tmp_path()
        before_dir, after_dir, train_path = EvidenceCliFixture().build(tmp_path)
        json_path = tmp_path / "evidence.json"
        report_path = tmp_path / "evidence.txt"

        code = main(
            ["report", "health-evidence",
                "--before-audit",
                str(before_dir / "health_rollouts.jsonl"),
                "--after-audit",
                str(after_dir / "health_rollouts.jsonl"),
                "--before-step",
                "10",
                "--after-step",
                "10",
                "--train-questions",
                str(train_path),
                "--seed",
                "0",
                "--resamples",
                "4",
                "--confidence-level",
                str(2 / 3),
                "--output-json",
                str(json_path),
                "--output-report",
                str(report_path),
            ]
        )

        assert code == 0
        first = json_path.read_bytes()
        row = json.loads(first)
        assert row["status"] == "complete"
        assert row["schema_version"] == 1
        train_bootstrap = row["bootstrap"]["full"]["train"]["group_imputed"]
        upstream_bootstrap = row["bootstrap"]["full"]["upstream"]["group_imputed"]
        assert train_bootstrap["effective_cluster_count"] == 2
        assert train_bootstrap["effective_rollout_count"] == 2
        assert train_bootstrap["missing_after_count"] == 1
        assert train_bootstrap["metrics"]["accuracy"]["observed"] == 0.5
        assert upstream_bootstrap["metrics"]["auroc"]["defined_count"] == 0
        assert upstream_bootstrap["metrics"]["auroc"]["undefined_count"] == 4
        assert (
            row["bootstrap"]["deduplicated"]["train"]["group_imputed"][
                "effective_cluster_count"
            ]
            == 1
        )
        assert row["before"]["comparison"]["full"]["record_count"] == 3
        assert row["after"]["comparison"]["deduplicated"]["record_count"] == 1
        assert row["before"]["confidence"]["distributions"]["correct"]["rollout_count"] == 1
        assert row["paired_outcomes"]["counts"] == {
            "gained": 1,
            "lost": 0,
            "unchanged": 1,
            "missing": 1,
        }
        assert (
            row["paired_outcomes"]["decompositions"]["gained"]["after"]["format"]["false"]
            == 1
        )
        assert row["views"]["full"]["paired_outcomes"]["counts"] == {
            "gained": 1,
            "lost": 0,
            "unchanged": 1,
            "missing": 1,
        }
        assert row["views"]["deduplicated"]["paired_outcomes"]["counts"] == {
            "gained": 1,
            "lost": 0,
            "unchanged": 0,
            "missing": 1,
        }
        history = row["historical_auroc_criterion"]
        assert history["criterion"] == "AUROC >= 0.6"
        assert history["facts"] == [
            {"step": 0, "auroc": 0.5497600, "meets_criterion": False},
            {"step": 10, "auroc": 0.5893516, "meets_criterion": False},
        ]
        assert "not recomputed" in history["status"]
        text = report_path.read_text(encoding="utf-8")
        assert "Question-cluster paired bootstrap" in text
        assert "insufficient" not in text
        assert "step 0 AUROC=0.5497600" in text
        assert "step 10 AUROC=0.5893516" in text
        assert "upstream" in text
        assert "missing after: 1" in text

        second_path = tmp_path / "evidence-repeat.json"
        assert (
            main(
                ["report", "health-evidence",
                    "--before-audit",
                    str(before_dir / "health_rollouts.jsonl"),
                    "--after-audit",
                    str(after_dir / "health_rollouts.jsonl"),
                    "--before-step",
                    "10",
                    "--after-step",
                    "10",
                    "--train-questions",
                    str(train_path),
                    "--seed",
                    "0",
                    "--resamples",
                    "4",
                    "--confidence-level",
                    str(2 / 3),
                    "--output-json",
                    str(second_path),
                    "--output-report",
                    str(tmp_path / "evidence-repeat.txt"),
                ]
            )
            == 0
        )
        assert second_path.read_bytes() == first

    def test_aggregate_only_history_returns_insufficient_evidence_without_intervals(self):
        tmp_path = self._tmp_path()
        history_path = tmp_path / "health_metrics.jsonl"
        history_path.write_text(
            json.dumps({"step": 0, "data": {"health/auroc": 0.5497600}}) + "\n",
            encoding="utf-8",
        )
        json_path = tmp_path / "history.json"
        report_path = tmp_path / "history.txt"

        code = main(
            ["report", "health-evidence",
                "--history-aggregate",
                str(history_path),
                "--output-json",
                str(json_path),
                "--output-report",
                str(report_path),
            ]
        )

        assert code == 0
        row = json.loads(json_path.read_text(encoding="utf-8"))
        assert row["status"] == "insufficient_evidence"
        assert row["unavailable_analyses"] == [
            "per_sample",
            "confidence_distributions",
            "ties",
            "paired",
            "question_cluster_bootstrap",
            "length_format_parse_finish_buckets",
        ]
        assert row["bootstrap"] is None
        assert "independent_rollout_interval_generated" not in json.dumps(row)
        assert "distribution_reconstructed_from_means" not in json.dumps(row)
        text = report_path.read_text(encoding="utf-8")
        assert "insufficient_evidence" in text
        assert "step 0 AUROC=0.5497600" in text
        assert "step 10 AUROC=0.5893516" in text

    def test_empty_deduplicated_view_is_explicit_without_erasing_full_view(self):
        tmp_path = self._tmp_path()
        before_dir, after_dir, train_path = EvidenceCliFixture().build(tmp_path)
        train_path.write_text(
            json.dumps({"question": "q0"}) + "\n" + json.dumps({"question": "q1"}) + "\n",
            encoding="utf-8",
        )

        report = main(
            ["report", "health-evidence",
                "--before-audit",
                str(before_dir / "health_rollouts.jsonl"),
                "--after-audit",
                str(after_dir / "health_rollouts.jsonl"),
                "--before-step",
                "10",
                "--after-step",
                "10",
                "--train-questions",
                str(train_path),
                "--seed",
                "0",
                "--resamples",
                "2",
                "--output-json",
                str(tmp_path / "all-overlap.json"),
                "--output-report",
                str(tmp_path / "all-overlap.txt"),
            ]
        )

        assert report == 0
        row = json.loads((tmp_path / "all-overlap.json").read_text(encoding="utf-8"))
        assert row["status"] == "complete"
        assert row["bootstrap"]["full"]["train"]["group_imputed"]["status"] == "complete"
        assert row["bootstrap"]["deduplicated"]["train"]["group_imputed"]["status"] == (
            "insufficient_paired_evidence"
        )
        assert row["bootstrap"]["deduplicated"]["train"]["group_imputed"]["metrics"] is None

    def test_saved_run_configuration_and_readable_diagnostic_details_are_included(self):
        tmp_path = self._tmp_path()
        before_dir, after_dir, train_path = EvidenceCliFixture().build(tmp_path)
        summary = {
            "slice": {
                "path": "/private/must-not-be-copied",
                "size": 2,
                "rollouts_per_question": 2,
                "signature": "fixture-signature",
            },
            "decoding": {"temperature": 0.7, "seed": 43, "solve_max_tokens": 4096},
        }
        for directory in (before_dir, after_dir):
            (directory / "health_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )

        assert (
            main(
                ["report", "health-evidence",
                    "--before-audit",
                    str(before_dir / "health_rollouts.jsonl"),
                    "--after-audit",
                    str(after_dir / "health_rollouts.jsonl"),
                    "--before-step",
                    "10",
                    "--after-step",
                    "10",
                    "--train-questions",
                    str(train_path),
                    "--seed",
                    "0",
                    "--resamples",
                    "2",
                    "--output-json",
                    str(tmp_path / "details.json"),
                    "--output-report",
                    str(tmp_path / "details.txt"),
                ]
            )
            == 0
        )
        row = json.loads((tmp_path / "details.json").read_text(encoding="utf-8"))
        assert row["configuration"]["before_saved"]["decoding"]["seed"] == 43
        assert row["configuration"]["after_saved"]["slice"]["signature"] == (
            "fixture-signature"
        )
        assert "must-not-be-copied" not in json.dumps(row)
        text = (tmp_path / "details.txt").read_text(encoding="utf-8")
        assert "cross-outcome tied pairs" in text
        assert "reask" in text
        assert "solve_length_bucket" in text
        assert "upstream" in text

    def test_after_only_train_overlap_is_excluded_from_every_deduplicated_view(self):
        tmp_path = self._tmp_path()
        """Overlap position must not relabel or break the surviving paired rollout."""
        for overlap_first in (True, False):
            case = tmp_path / ("head" if overlap_first else "tail")
            before_dir = case / "before"
            after_dir = case / "after"
            before = HealthAuditWriter(before_dir)
            after = HealthAuditWriter(after_dir)
            scenario.save_rollout(
                before,
                slice_index=0,
                question="kept question",
                outcome_train=0,
                confidence=0.2,
            )
            if overlap_first:
                scenario.save_rollout(
                    after,
                    slice_index=1,
                    question="train question",
                    outcome_train=0,
                    confidence=0.9,
                )
            scenario.save_rollout(
                after,
                slice_index=0,
                question="kept question",
                gold="4",
                solve="<answer>4</answer>",
                outcome_train=1,
                confidence=0.8,
            )
            if not overlap_first:
                scenario.save_rollout(
                    after,
                    slice_index=1,
                    question="train question",
                    outcome_train=0,
                    confidence=0.9,
                )
            train_path = case / "train.jsonl"
            train_path.write_text(
                json.dumps({"question": "train question"}) + "\n", encoding="utf-8"
            )
            output = case / "evidence.json"

            assert (
                main(
                    ["report", "health-evidence",
                        "--before-audit",
                        str(before_dir / "health_rollouts.jsonl"),
                        "--after-audit",
                        str(after_dir / "health_rollouts.jsonl"),
                        "--before-step",
                        "10",
                        "--after-step",
                        "10",
                        "--train-questions",
                        str(train_path),
                        "--seed",
                        "0",
                        "--resamples",
                        "2",
                        "--output-json",
                        str(output),
                        "--output-report",
                        str(case / "evidence.txt"),
                    ]
                )
                == 0
            )
            row = json.loads(output.read_text(encoding="utf-8"))
            assert row["after"]["comparison"]["deduplicated"]["record_count"] == 1
            assert row["views"]["full"]["paired_outcomes"]["counts"] == {
                "gained": 1,
                "lost": 0,
                "unchanged": 0,
                "missing": 1,
            }
            assert row["views"]["deduplicated"]["paired_outcomes"]["counts"] == {
                "gained": 1,
                "lost": 0,
                "unchanged": 0,
                "missing": 0,
            }
            expected_accuracy = {"train": 1.0, "upstream": 0.0}
            for protocol in ("train", "upstream"):
                result = row["bootstrap"]["deduplicated"][protocol]["group_imputed"]
                assert result["effective_cluster_count"] == 1
                assert result["effective_rollout_count"] == 1
                assert result["missing_before_count"] == 0
                assert result["missing_after_count"] == 0
                assert (
                    result["metrics"]["accuracy"]["observed"] == expected_accuracy[protocol]
                )

    def test_record_order_and_unmatched_rollouts_do_not_swap_bootstrap_labels(self):
        tmp_path = self._tmp_path()
        before_dir = tmp_path / "before"
        after_dir = tmp_path / "after"
        before = HealthAuditWriter(before_dir)
        after = HealthAuditWriter(after_dir)
        for writer, outcomes in (
            (before, (("q-a", 0), ("q-b", 1))),
            (after, (("q-c", 0), ("q-b", 0))),
        ):
            for slice_index, (question, outcome) in enumerate(outcomes):
                scenario.save_rollout(
                    writer,
                    slice_index=slice_index,
                    question=question,
                    gold="4",
                    solve="<answer>4</answer>",
                    outcome_train=outcome,
                    confidence=0.5,
                )
        output = tmp_path / "reordered.json"

        assert (
            main(
                ["report", "health-evidence",
                    "--before-audit",
                    str(before_dir / "health_rollouts.jsonl"),
                    "--after-audit",
                    str(after_dir / "health_rollouts.jsonl"),
                    "--before-step",
                    "10",
                    "--after-step",
                    "10",
                    "--seed",
                    "0",
                    "--resamples",
                    "2",
                    "--output-json",
                    str(output),
                    "--output-report",
                    str(tmp_path / "reordered.txt"),
                ]
            )
            == 0
        )
        row = json.loads(output.read_text(encoding="utf-8"))
        assert row["views"]["full"]["paired_outcomes"]["counts"] == {
            "gained": 0,
            "lost": 1,
            "unchanged": 0,
            "missing": 2,
        }
        assert {
            item["identity"]["question_hash"]
            for item in row["views"]["full"]["paired_outcomes"]["missing"]
        } == {
            hashlib.sha256(question.encode("utf-8")).hexdigest()
            for question in ("q-a", "q-c")
        }
        expected = {"train": -1.0, "upstream": 0.0}
        for protocol, accuracy in expected.items():
            result = row["bootstrap"]["full"][protocol]["group_imputed"]
            assert result["metrics"]["accuracy"]["observed"] == accuracy
            assert result["missing_before_count"] == 1
            assert result["missing_after_count"] == 1

    def test_composer_rejects_comparison_records_missing_saved_audits(self):
        tmp_path = self._tmp_path()
        """Saved/label mismatch must fail rather than silently dropping evidence."""


        before_dir = tmp_path / "before"
        after_dir = tmp_path / "after"
        scenario.save_rollout(HealthAuditWriter(before_dir), question="kept")
        scenario.save_rollout(HealthAuditWriter(after_dir), question="kept")
        before_audits = HealthAuditReader(before_dir / "health_rollouts.jsonl").read(
            step=10
        )
        after_audits = HealthAuditReader(after_dir / "health_rollouts.jsonl").read(step=10)


        with pytest.raises(ValueError, match="comparison labels without saved audits"):
            HealthEvidenceComposer(comparison=ExtraLabelComparison()).compose(
                before_audits,
                after_audits,
                (),
                before_dir / "health_rollouts.jsonl",
                after_dir / "health_rollouts.jsonl",
                10,
                10,
                BootstrapConfig(resample_count=1),
                {},
            )

    def test_cli_serializes_mixed_missing_and_completed_finish_reason_buckets(self):
        tmp_path = self._tmp_path()
        for step, directory in ((0, tmp_path / "before"), (10, tmp_path / "after")):
            writer = HealthAuditWriter(directory)
            scenario.save_rollout(writer, question="shared", outcome_train=int(step == 0))
            scenario.save_rollout(writer, slice_index=1, question="other", solve="")
            scenario.save_rollout(
                writer,
                slice_index=2,
                question="ordinary-gain",
                outcome_train=int(step != 0),
                format_valid=bool(step),
            )
            rows = [
                json.loads(line)
                for line in (directory / "health_rollouts.jsonl").read_text().splitlines()
            ]
            for row in rows:
                row["health_step"] = step
                if row["slice_index"] == 1 and step == 0:
                    row["generation_status"] = "failed"
                    row["error_type"] = "GenerationError"
                    row["error_stage"] = "solve_generation"
                    row["error_message"] = "generation stopped"
                    row["solve_finish_reason"] = None
                    row["scoring_finish_reason"] = None
                elif row["slice_index"] == 1:
                    row["outcome_train"] = 1
                    row["format_valid"] = True
            with (directory / "health_rollouts.jsonl").open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

        output = tmp_path / "evidence.json"
        code = main(
            ["report", "health-evidence",
                "--before-audit",
                str(tmp_path / "before" / "health_rollouts.jsonl"),
                "--after-audit",
                str(tmp_path / "after" / "health_rollouts.jsonl"),
                "--before-step",
                "0",
                "--after-step",
                "10",
                "--resamples",
                "2",
                "--output-json",
                str(output),
            ]
        )

        assert code == 0
        report = json.loads(output.read_text())
        finish = report["paired_outcomes"]["decompositions"]["lost"]["after"]
        assert finish["solve_finish_reason"] == {"stop": 1}
        finish = report["paired_outcomes"]["decompositions"]["gained"]["before"]
        assert finish["solve_finish_reason"] == {"stop": 1, "none": 1}
        assert finish["scoring_finish_reason"] == {"stop": 1, "none": 1}

    def test_single_audit_file_selects_each_checkpoint_attempt_and_strict_mode(self):
        tmp_path = self._tmp_path()
        audit_path = tmp_path / "health_rollouts.jsonl"
        writer = HealthAuditWriter(tmp_path)
        for step, attempt, outcome in (
            (0, "before", 0),
            (0, "before-retry", 0),
            (10, "after", 1),
        ):
            scenario.save_rollout(writer, question="same", outcome_train=outcome)
            rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
            rows[-1] = dict(rows[-1], health_step=step, attempt_id=attempt)
            audit_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        report = (
            HealthEvidenceReportService()
            .build(
                before_audit=audit_path,
                after_audit=audit_path,
                before_step=0,
                after_step=10,
                before_attempt_id="before-retry",
                after_attempt_id="after",
                config=BootstrapConfig(resample_count=1),
            )
            .as_row()
        )
        assert report["configuration"]["before_saved"]["attempt_ids"] == ["before-retry"]
        assert report["configuration"]["after_saved"]["attempt_ids"] == ["after"]
        assert report["status"] == "incomplete_attempt_evidence"
        assert report["configuration"]["selection"]["before"]["complete_aggregate"] is False
        assert "health_metrics.jsonl is absent" in (
            report["configuration"]["selection"]["before"]["reason"]
        )
        assert report["paired_outcomes"]["counts"]["gained"] == 1
        assert main(["report", "health-evidence"]) == 0
        assert main(["report", "health-evidence", "--strict-evidence"]) == 3

    def test_explicit_partial_attempt_is_not_reported_as_complete(self):
        tmp_path = self._tmp_path()
        audit_path = tmp_path / "health_rollouts.jsonl"
        scenario.save_rollout(
            HealthAuditWriter(tmp_path),
            question="same",
            outcome_train=1,
            confidence=0.8,
        )
        rows = [
            dict(json.loads(line), attempt_id="partial")
            for line in audit_path.read_text().splitlines()
        ]
        audit_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (tmp_path / "health_metrics.jsonl").write_text(
            json.dumps({
                "step": 10,
                "attempt_id": "partial",
                "data": {"health/n": 4},
            }) + "\n"
        )

        report = (
            HealthEvidenceReportService()
            .build(
                before_audit=audit_path,
                after_audit=audit_path,
                before_step=10,
                after_step=10,
                before_attempt_id="partial",
                after_attempt_id="partial",
                config=BootstrapConfig(resample_count=1),
            )
            .as_row()
        )

        assert report["status"] == "incomplete_attempt_evidence"
        for side in ("before", "after"):
            selection = report["configuration"]["selection"][side]
            assert selection["complete_aggregate"] is False
            assert "expected 4" in selection["reason"]
            assert "found 1" in selection["reason"]
        output = tmp_path / "partial.json"
        assert main(["report", "health-evidence",
            "--before-audit", str(audit_path),
            "--after-audit", str(audit_path),
            "--before-step", "10",
            "--after-step", "10",
            "--before-attempt-id", "partial",
            "--after-attempt-id", "partial",
            "--resamples", "1",
            "--output-json", str(output),
            "--strict-evidence",
        ]) == 3
        assert json.loads(output.read_text())["status"] == "incomplete_attempt_evidence"

    def test_bootstrap_reports_both_confidence_protocol_views(self):
        tmp_path = self._tmp_path()
        before_dir = tmp_path / "before"
        after_dir = tmp_path / "after"
        for directory, confidence, second_correct in (
            (before_dir, 0.75, 1),
            (after_dir, 0.25, 0),
        ):
            writer = HealthAuditWriter(directory)
            scenario.save_rollout(
                writer, question="one", confidence=confidence, confidence_scored=None,
                gold="3", solve="<answer>3</answer>", outcome_train=0,
            )
            scenario.save_rollout(
                writer,
                slice_index=1,
                question="two",
                confidence=confidence,
                confidence_scored=0.5,
                outcome_train=second_correct,
                gold=str(2 + second_correct),
                solve=f"<answer>{2 + second_correct}</answer>",
                format_valid=True,
            )
        report = (
            HealthEvidenceReportService()
            .build(
                before_audit=before_dir / "health_rollouts.jsonl",
                after_audit=after_dir / "health_rollouts.jsonl",
                before_step=10,
                after_step=10,
                config=BootstrapConfig(seed=3, resample_count=8),
            )
            .as_row()
        )

        assert set(report["bootstrap"]["full"]) == {"train", "upstream"}
        assert set(report["bootstrap"]["full"]["upstream"]) == {
            "group_imputed",
            "parse_failure_zero",
        }
        imputed = report["bootstrap"]["full"]["train"]["group_imputed"]
        zero = report["bootstrap"]["full"]["train"]["parse_failure_zero"]
        assert imputed["metrics"]["brier"]["observed"] != zero["metrics"]["brier"]["observed"]
        assert zero["metrics"]["brier"]["observed"] == 0.0
