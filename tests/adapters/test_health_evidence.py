"""Offline composition and CLI acceptance for ticket #29."""

import json

from cygnus.adapters.health_audit import HealthAuditWriter
from scripts.report_health_evidence import HealthEvidenceReportCommand
from tests.adapters.test_health_comparison import save_rollout


class EvidenceCliFixture:
    """Saved audit-only fixture with no generator, model, or remote service."""

    def build(self, tmp_path):
        before_dir = tmp_path / "before"
        after_dir = tmp_path / "after"
        before = HealthAuditWriter(before_dir)
        after = HealthAuditWriter(after_dir)
        save_rollout(
            before,
            slice_index=0,
            rollout_index=0,
            question="q0",
            outcome_train=0,
            confidence=0.2,
        )
        save_rollout(
            before,
            slice_index=0,
            rollout_index=1,
            question="q0",
            outcome_train=1,
            confidence=0.8,
        )
        save_rollout(
            before,
            slice_index=1,
            rollout_index=0,
            question="q1",
            gold="4",
            solve="<answer>4</answer>",
            outcome_train=0,
            confidence=0.4,
        )
        save_rollout(
            after,
            slice_index=0,
            rollout_index=0,
            question="q0",
            outcome_train=1,
            confidence=0.4,
        )
        save_rollout(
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


def test_cli_composes_labels_confidence_pairing_bootstrap_and_history(tmp_path):
    before_dir, after_dir, train_path = EvidenceCliFixture().build(tmp_path)
    json_path = tmp_path / "evidence.json"
    report_path = tmp_path / "evidence.txt"

    code = HealthEvidenceReportCommand().run(
        [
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
    assert row["bootstrap"]["full"]["train"]["effective_cluster_count"] == 2
    assert row["bootstrap"]["full"]["train"]["effective_rollout_count"] == 2
    assert row["bootstrap"]["full"]["train"]["missing_after_count"] == 1
    assert row["bootstrap"]["full"]["train"]["metrics"]["accuracy"]["observed"] == 0.5
    assert (
        row["bootstrap"]["full"]["upstream"]["metrics"]["auroc"]["defined_count"] == 0
    )
    assert (
        row["bootstrap"]["full"]["upstream"]["metrics"]["auroc"]["undefined_count"] == 4
    )
    assert row["bootstrap"]["deduplicated"]["train"]["effective_cluster_count"] == 1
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
        HealthEvidenceReportCommand().run(
            [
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


def test_aggregate_only_history_returns_insufficient_evidence_without_intervals(
    tmp_path,
):
    history_path = tmp_path / "health_metrics.jsonl"
    history_path.write_text(
        json.dumps({"step": 0, "data": {"health/auroc": 0.5497600}}) + "\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "history.json"
    report_path = tmp_path / "history.txt"

    code = HealthEvidenceReportCommand().run(
        [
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


def test_empty_deduplicated_view_is_explicit_without_erasing_full_view(tmp_path):
    before_dir, after_dir, train_path = EvidenceCliFixture().build(tmp_path)
    train_path.write_text(
        json.dumps({"question": "q0"}) + "\n" + json.dumps({"question": "q1"}) + "\n",
        encoding="utf-8",
    )

    report = HealthEvidenceReportCommand().run(
        [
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
    assert row["bootstrap"]["full"]["train"]["status"] == "complete"
    assert row["bootstrap"]["deduplicated"]["train"]["status"] == (
        "insufficient_paired_evidence"
    )
    assert row["bootstrap"]["deduplicated"]["train"]["metrics"] is None


def test_saved_run_configuration_and_readable_diagnostic_details_are_included(tmp_path):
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
        HealthEvidenceReportCommand().run(
            [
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
