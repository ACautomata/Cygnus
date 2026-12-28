"""Behavior of the health attempt selection service over saved JSONL files."""

import tempfile
import unittest
from pathlib import Path
import json

import pytest

from cygnus.adapters.health_attempts import (
    HealthAttemptSelectionService,
    SelectedHealthAttempt,
)
from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.run_report import AcceptanceEvaluator
from tests.adapters.test_health_audit import AuditFixture

from cygnus.adapters import health_reconciliation


class TestHealthAttempts(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_service_selects_latest_complete_attempt_and_reports_discarded_attempts(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(metrics_path.read_text().strip())
        for row in rows:
            row["attempt_id"] = "attempt-first"
        aggregate["attempt_id"] = "attempt-first"
        fixture.write_rows(tmp_path, rows)
        metrics_path.write_text(json.dumps(aggregate) + "\n")

        with (tmp_path / "health_rollouts.jsonl").open("a") as handle:
            handle.write(
                json.dumps(dict(rows[0], attempt_id="attempt-second")) + "\n"
            )
        with metrics_path.open("a") as handle:
            handle.write(
                json.dumps(dict(aggregate, attempt_id="attempt-second")) + "\n"
            )
        with (tmp_path / "health_rollouts.jsonl").open("a") as handle:
            for row in rows[1:]:
                handle.write(
                    json.dumps(dict(row, attempt_id="attempt-second")) + "\n"
                )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=tmp_path / "health_rollouts.jsonl"
        )

        assert isinstance(result, SelectedHealthAttempt)
        assert result.aggregate["attempt_id"] == "attempt-second"
        assert result.aggregate["data"]["health/n"] == aggregate["data"]["health/n"]
        assert {row.attempt_id for row in result.audits} == {"attempt-second"}
        assert len(result.audits) == 4
        assert result.discarded == (
            {
                "attempt_id": "attempt-first",
                "record_count": 4,
                "reason": "superseded by a later complete attempt",
            },
        )
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": "attempt-first",
                "kind": "discarded_attempt",
                "detail": "superseded by a later complete attempt",
            },
        )
        selected = HealthAuditReader(
            tmp_path / "health_rollouts.jsonl"
        ).select_attempt(10)
        assert [row.rollout_id for row in result.audits] == [
            row.rollout_id for row in selected
        ]
        assert result.aggregate["data"] == aggregate["data"]

    def test_service_explicit_attempt_id_selects_that_complete_attempt(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(metrics_path.read_text().strip())
        audit_path = tmp_path / "health_rollouts.jsonl"
        audit_path.write_text(
            "".join(
                json.dumps(dict(row, attempt_id="first")) + "\n" for row in rows
            )
            + "".join(
                json.dumps(dict(row, attempt_id="second")) + "\n" for row in rows
            )
        )
        metrics_path.write_text(
            json.dumps(dict(aggregate, attempt_id="first")) + "\n"
            + json.dumps(dict(aggregate, attempt_id="second")) + "\n"
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path, attempt_id="first"
        )

        assert result.aggregate["attempt_id"] == "first"
        assert {row.attempt_id for row in result.audits} == {"first"}
        assert len(result.audits) == 4
        assert result.discarded == (
            {
                "attempt_id": "second",
                "record_count": 4,
                "reason": "not the explicitly selected attempt",
            },
        )
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": "second",
                "kind": "discarded_attempt",
                "detail": "not the explicitly selected attempt",
            },
        )

    def test_service_explicit_missing_attempt_reports_selection_error(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        fixture.write_rows(
            tmp_path, [dict(row, attempt_id="present") for row in rows]
        )
        metrics_path.write_text(
            json.dumps(
                dict(json.loads(metrics_path.read_text()), attempt_id="present")
            )
            + "\n"
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path, attempt_id="missing"
        )

        assert result.aggregate is None
        assert result.audits == ()
        assert result.discarded == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "missing health audit attempt 'missing' for step 10",
            },
        )

    def test_service_rejects_incomplete_attempts_and_reports_selection_error(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        fixture.write_rows(
            tmp_path, [dict(row, attempt_id="complete") for row in rows]
        )
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }
        metrics_path.write_text(json.dumps(failed) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path
        )

        assert result.aggregate is None
        assert result.audits == ()
        assert result.discarded == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": (
                    "no complete aggregate health attempt: failed: preempted; "
                    "complete: no aggregate row; interrupted"
                ),
            },
        )

    def test_service_keeps_complete_attempt_and_discards_failed_later_aggregate(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        fixture.write_rows(
            tmp_path, [dict(row, attempt_id="complete") for row in rows]
        )
        aggregate = dict(
            json.loads(metrics_path.read_text()), attempt_id="complete"
        )
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }
        metrics_path.write_text(
            json.dumps(aggregate) + "\n" + json.dumps(failed) + "\n"
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path
        )

        assert result.aggregate["attempt_id"] == "complete"
        assert result.discarded == (
            {
                "attempt_id": "failed",
                "record_count": 0,
                "reason": "preempted",
            },
        )
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": "failed",
                "kind": "discarded_attempt",
                "detail": "preempted",
            },
        )

    def test_service_discards_interrupted_audit_attempt_without_aggregate(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        for row in rows:
            row["attempt_id"] = "complete"
        fixture.write_rows(
            tmp_path, rows + [dict(rows[0], attempt_id="killed")]
        )
        aggregate = dict(
            json.loads(metrics_path.read_text()), attempt_id="complete"
        )
        metrics_path.write_text(json.dumps(aggregate) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path
        )

        assert result.aggregate["attempt_id"] == "complete"
        assert result.discarded == (
            {
                "attempt_id": "killed",
                "record_count": 1,
                "reason": "no aggregate row; interrupted",
            },
        )
        assert result.issues[0]["kind"] == "discarded_attempt"
        assert result.issues[0]["attempt_id"] == "killed"

    def test_service_reports_audit_error_issue_on_the_selected_aggregate(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(metrics_path.read_text())
        aggregate["data"]["health/audit_error"] = "one audit write still missing"
        metrics_path.write_text(json.dumps(aggregate) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, allow_audit_errors=True
        )

        assert result.aggregate["attempt_id"] == "legacy-unidentified"
        assert result.audits == ()
        assert result.discarded == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": "legacy-unidentified",
                "kind": "audit_error",
                "detail": "one audit write still missing",
            },
        )
        rejected = HealthAttemptSelectionService().select(10, metrics_path)
        assert rejected.aggregate is None
        assert rejected.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": (
                    "no complete aggregate health attempt: "
                    "legacy-unidentified: one audit write still missing"
                ),
            },
        )

    def test_standalone_audit_export_returns_the_only_attempts_audits(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        (tmp_path / "health_metrics.jsonl").unlink()
        rows = fixture.rows(tmp_path)
        fixture.write_rows(
            tmp_path, [dict(row, attempt_id="only") for row in rows]
        )

        result = HealthAttemptSelectionService().select(
            10, None, audit_path=audit_path
        )

        assert result.aggregate is None
        assert result.discarded == ()
        assert result.issues == ()
        assert len(result.audits) == 4
        assert {row.attempt_id for row in result.audits} == {"only"}
        selected = HealthAuditReader(audit_path).select_attempt(10)
        assert [row.rollout_id for row in result.audits] == [
            row.rollout_id for row in selected
        ]

    def test_missing_aggregate_file_with_one_attempt_uses_standalone_export(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        metrics_path.unlink()
        fixture.write_rows(
            tmp_path,
            [dict(row, attempt_id="only") for row in fixture.rows(tmp_path)],
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path
        )

        assert result.aggregate is None
        assert result.issues == ()
        assert len(result.audits) == 4

    def test_standalone_audit_export_rejects_multiple_attempts_like_the_reader(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        (tmp_path / "health_metrics.jsonl").unlink()
        rows = fixture.rows(tmp_path)
        fixture.write_rows(
            tmp_path,
            [
                dict(row, attempt_id="first" if index < 2 else "second")
                for index, row in enumerate(rows)
            ],
        )

        result = HealthAttemptSelectionService().select(
            10, None, audit_path=audit_path
        )

        detail = (
            "no complete aggregate health attempt for step 10; "
            "an explicit --attempt-id selects saved audit rows for diagnosis"
        )
        assert result.aggregate is None
        assert result.audits == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": detail,
            },
        )
        with pytest.raises(ValueError) as caught:
            HealthAuditReader(audit_path).select_attempt(10)
        assert str(caught.value) == detail

    def test_standalone_audit_export_selects_an_explicit_attempt_for_diagnosis(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        (tmp_path / "health_metrics.jsonl").unlink()
        rows = fixture.rows(tmp_path)
        fixture.write_rows(
            tmp_path,
            [
                dict(row, attempt_id="first" if index < 2 else "second")
                for index, row in enumerate(rows)
            ],
        )

        result = HealthAttemptSelectionService().select(
            10, None, audit_path=audit_path, attempt_id="second"
        )

        assert result.aggregate is None
        assert result.discarded == ()
        assert result.issues == ()
        assert len(result.audits) == 2
        assert {row.attempt_id for row in result.audits} == {"second"}
        selected = HealthAuditReader(audit_path).select_attempt(10, "second")
        assert [row.rollout_id for row in result.audits] == [
            row.rollout_id for row in selected
        ]

    def test_standalone_audit_export_reports_a_missing_explicit_attempt(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        (tmp_path / "health_metrics.jsonl").unlink()

        result = HealthAttemptSelectionService().select(
            10, None, audit_path=audit_path, attempt_id="missing"
        )

        assert result.aggregate is None
        assert result.audits == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "missing health audit attempt 'missing' for step 10",
            },
        )

    def test_standalone_audit_export_with_zero_attempts_matches_the_reader(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        (tmp_path / "health_metrics.jsonl").unlink()
        fixture.write_rows(tmp_path, [])

        result = HealthAttemptSelectionService().select(
            10, None, audit_path=audit_path
        )

        assert result == SelectedHealthAttempt(None, (), (), ())
        assert HealthAuditReader(audit_path).select_attempt(10) == []

    def test_aggregate_only_selects_the_latest_complete_aggregate(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        audit_path = tmp_path / "health_rollouts.jsonl"
        audit_path.unlink()
        aggregate = json.loads(metrics_path.read_text().strip())
        first = dict(aggregate, attempt_id="attempt-first")
        second = dict(aggregate, attempt_id="attempt-second")
        metrics_path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path, allow_aggregate_only=True
        )

        assert result.aggregate["attempt_id"] == "attempt-second"
        assert result.audits == ()
        assert result.discarded == (
            {
                "attempt_id": "attempt-first",
                "record_count": 0,
                "reason": "superseded by a later complete attempt",
            },
        )
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": "attempt-first",
                "kind": "discarded_attempt",
                "detail": "superseded by a later complete attempt",
            },
        )

    def test_aggregate_only_with_missing_metrics_file_reports_missing_row(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        metrics_path.unlink()

        result = HealthAttemptSelectionService().select(
            10, metrics_path, allow_aggregate_only=True
        )

        assert result.aggregate is None
        assert result.audits == ()
        assert result.discarded == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "missing aggregate health row for step 10",
            },
        )

    def test_aggregate_only_with_zero_step_rows_reports_missing_row(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        (tmp_path / "health_rollouts.jsonl").unlink()
        aggregate = json.loads(metrics_path.read_text())
        metrics_path.write_text(
            json.dumps(dict(aggregate, step=20, attempt_id="other")) + "\n"
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, allow_aggregate_only=True
        )

        assert result.aggregate is None
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "missing aggregate health row for step 10",
            },
        )

    def test_aggregate_only_rejects_a_failed_attempt(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        (tmp_path / "health_rollouts.jsonl").unlink()
        metrics_path.write_text(
            json.dumps(
                {
                    "step": 10,
                    "attempt_id": "failed",
                    "data": {"health/n": 0, "health/error": "preempted"},
                }
            )
            + "\n"
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, allow_aggregate_only=True
        )

        assert result.aggregate is None
        assert result.audits == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "health attempt is incomplete: preempted",
            },
        )

    def test_metrics_file_without_step_aggregate_rejects_present_audits_like_reader(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        fixture.write_rows(
            tmp_path,
            [
                dict(row, attempt_id="partial")
                for row in fixture.rows(tmp_path)
            ],
        )
        aggregate = json.loads(metrics_path.read_text())
        metrics_path.write_text(json.dumps(dict(aggregate, step=20)) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path
        )

        detail = (
            "no complete aggregate health attempt for step 10; "
            "an explicit --attempt-id selects saved audit rows for diagnosis"
        )
        assert result.aggregate is None
        assert result.audits == ()
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": detail,
            },
        )
        with pytest.raises(ValueError) as caught:
            HealthAuditReader(audit_path).select_attempt(10)
        assert str(caught.value) == detail

    def test_explicit_partial_attempt_returns_audits_for_diagnosis(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        audit_path = tmp_path / "health_rollouts.jsonl"
        metrics_path = tmp_path / "health_metrics.jsonl"
        fixture.write_rows(
            tmp_path,
            [
                dict(row, attempt_id="partial")
                for row in fixture.rows(tmp_path)
            ],
        )
        aggregate = json.loads(metrics_path.read_text())
        metrics_path.write_text(json.dumps(dict(aggregate, step=20)) + "\n")

        result = HealthAttemptSelectionService().select(
            10, metrics_path, audit_path=audit_path, attempt_id="partial"
        )

        assert result.aggregate is None
        assert len(result.audits) == 4
        assert {row.attempt_id for row in result.audits} == {"partial"}
        assert result.issues == (
            {
                "step": 10,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "missing aggregate health row for step 10",
            },
        )
        assert len(HealthAuditReader(audit_path).select_attempt(10, "partial")) == 4

    def test_service_issues_match_the_existing_run_report_issue_derivation(self):
        tmp_path = self._tmp_path
        fixture = AuditFixture()
        fixture.save(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        aggregate = dict(
            json.loads(metrics_path.read_text()), attempt_id="complete"
        )
        aggregate["data"] = dict(
            aggregate["data"], **{"health/audit_error": "one audit gap"}
        )
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }
        records = [aggregate, failed]
        metrics_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records)
        )

        result = HealthAttemptSelectionService().select(
            10, metrics_path, allow_audit_errors=True
        )

        assert result.aggregate["attempt_id"] == "complete"
        assert result.issues == AcceptanceEvaluator.health_issues(records)

    def test_service_selects_recorded_health_rows_once_per_step_with_issues(self):
        service = HealthAttemptSelectionService()
        records = [
            {"step": 10, "attempt_id": "complete", "data": {"health/n": 4}},
            {
                "step": 10,
                "attempt_id": "failed",
                "data": {"health/n": 0, "health/error": "preempted"},
            },
            {
                "step": 20,
                "attempt_id": "bad",
                "data": {"health/n": "invalid"},
            },
        ]

        selected = service.select_records(records, allow_audit_errors=True)

        assert list(selected) == [10, 20]
        assert selected[10].aggregate["attempt_id"] == "complete"
        assert selected[10].issues == (
            {
                "step": 10,
                "attempt_id": "failed",
                "kind": "discarded_attempt",
                "detail": "preempted",
            },
        )
        assert selected[20].aggregate is None
        assert selected[20].issues == (
            {
                "step": 20,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": "aggregate health/n must be an integer",
            },
        )

    def test_health_metrics_reader_is_removed(self):
        assert "Health" + "MetricsReader" not in vars(health_reconciliation)
