"""Public behavior of the saved health evidence reader and reconciler."""

import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from cygnus.adapters.health import HealthMetricsWriter
from cygnus.adapters.health_audit import (
    HEALTH_AUDIT_SCHEMA_VERSION,
    HealthAuditPayload,
    HealthAuditReader,
    HealthAuditWriter,
)
from cygnus.adapters.health_reconciliation import (
    HealthAuditReconciler,
    HealthEvidenceUnavailable,
)
from tests.adapters.test_health import HealthRunnerHarness

from cygnus.cli import main
from cygnus.adapters import health_audit
import subprocess
import sys
import unittest
import tempfile
import contextlib
import io
import types


class StreamingJsonl:
    def iter_rows(self, path, *, mark_unterminated=False):
        assert mark_unterminated is False
        with Path(path).open() as handle:
            for line_number, line in enumerate(handle, start=1):
                yield line_number, {"ref": json.loads(line)["ref"]}

    def repair_for_append(self, path):
        return []

class AuditFixture:
    """Run the existing health fakes once and persist both public reports."""

    def save(self, tmp_path):
        harness = HealthRunnerHarness()
        config = harness.config()
        config = replace(config, output_dir=str(tmp_path))
        writer = HealthAuditWriter(tmp_path)
        check = asyncio.run(harness.runner(audit_writer=writer).run(step=10))
        HealthMetricsWriter(
            output_dir=tmp_path,
            config=config,
            slice_signature="fixture-slice",
        ).write(step=10, report=check.report, timing=check.timing)
        return check

    def rows(self, tmp_path):
        path = tmp_path / "health_rollouts.jsonl"
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def write_rows(self, tmp_path, rows):
        with (tmp_path / "health_rollouts.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


class OutputCapture:
    def __init__(self):
        self._out = io.StringIO()
        self._err = io.StringIO()
        self._stack = contextlib.ExitStack()

    def start(self):
        self._stack.enter_context(contextlib.redirect_stdout(self._out))
        self._stack.enter_context(contextlib.redirect_stderr(self._err))

    def stop(self):
        self._stack.close()

    def readouterr(self):
        out = self._out.getvalue()
        err = self._err.getvalue()
        self._out.seek(0)
        self._out.truncate(0)
        self._err.seek(0)
        self._err.truncate(0)
        return types.SimpleNamespace(out=out, err=err)


class TestHealthAudit(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def setUp(self):
        self.fixture = AuditFixture()
        self.capsys = OutputCapture()
        self.capsys.start()
        self.addCleanup(self.capsys.stop)

    def test_torn_final_jsonl_lines_are_recoverable_but_middle_damage_is_not(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        for name in ("health_rollouts.jsonl", "health_payloads.jsonl"):
            path = tmp_path / name
            with path.open("ab") as handle:
                handle.write(b'{"ref": "incomplete"')

        writer = HealthAuditWriter(tmp_path)
        records = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)
        assert len(records) == 4
        assert len(writer.torn_final_lines) == 2
        assert "health_payloads.jsonl:14" in writer.torn_final_lines[0]
        assert "health_rollouts.jsonl:5" in writer.torn_final_lines[1]

        # The next real run must append after a JSONL boundary in both files.
        resumed = HealthRunnerHarness()
        resumed_writer = HealthAuditWriter(tmp_path)
        asyncio.run(resumed.runner(audit_writer=resumed_writer).run(step=20))
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=20)) == 4
        for name in ("health_rollouts.jsonl", "health_payloads.jsonl"):
            with (tmp_path / name).open("rb") as handle:
                handle.seek(-1, 2)
                assert handle.read(1) == b"\n"

        # Use a separate snapshot so the writer's safe truncation does not erase
        # the condition that the offline reader must report.
        saved = tmp_path / "reconcile"
        fixture.save(saved)
        for name in ("health_rollouts.jsonl", "health_payloads.jsonl"):
            with (saved / name).open("ab") as handle:
                handle.write(b'{"ref": "incomplete"')
        reconciliation = HealthAuditReconciler().reconcile(
            saved / "health_rollouts.jsonl",
            saved / "health_metrics.jsonl",
            10,
        )
        assert reconciliation.status == "matched_with_torn_tail"
        assert len(reconciliation.torn_final_lines) == 2

        path = saved / "health_payloads.jsonl"
        lines = path.read_text().splitlines()
        lines[0] = "{broken"
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="health_payloads.jsonl:1"):
            HealthAuditReader(saved / "health_rollouts.jsonl").read_text(
                records[0].question_ref
            )

    def test_resumed_attempts_select_the_latest_complete_aggregate(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        first = fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        metrics_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(metrics_path.read_text().strip())
        for row in rows:
            row["attempt_id"] = "attempt-first"
        aggregate["attempt_id"] = "attempt-first"
        fixture.write_rows(tmp_path, rows)
        metrics_path.write_text(json.dumps(aggregate) + "\n")

        # A partial retry is present before the later complete aggregate row.
        with (tmp_path / "health_rollouts.jsonl").open("a") as handle:
            partial = dict(rows[0], attempt_id="attempt-second")
            handle.write(json.dumps(partial) + "\n")
        with metrics_path.open("a") as handle:
            handle.write(json.dumps(dict(aggregate, attempt_id="attempt-second")) + "\n")
        with (tmp_path / "health_rollouts.jsonl").open("a") as handle:
            for row in rows[1:]:
                handle.write(json.dumps(dict(row, attempt_id="attempt-second")) + "\n")

        result = HealthAuditReconciler().reconcile(
            tmp_path / "health_rollouts.jsonl", metrics_path, 10
        )
        assert result.status == "matched"
        assert result.record_count == 4
        assert result.attempt_id == "attempt-second"
        assert result.discarded_attempts == (
            {
                "attempt_id": "attempt-first",
                "record_count": 4,
                "reason": "superseded by a later complete attempt",
            },
        )
        assert result.recomputed.as_metrics() == first.report.as_metrics()

    def test_interrupted_attempt_without_an_aggregate_is_discarded(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        for row in rows:
            row["attempt_id"] = "complete"
        aggregate_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(aggregate_path.read_text())
        aggregate["attempt_id"] = "complete"
        fixture.write_rows(tmp_path, rows + [dict(rows[0], attempt_id="killed")])
        aggregate_path.write_text(json.dumps(aggregate) + "\n")

        result = HealthAuditReconciler().reconcile(
            tmp_path / "health_rollouts.jsonl", aggregate_path, 10
        )
        assert result.attempt_id == "complete"
        assert result.record_count == 4
        assert result.discarded_attempts == (
            {
                "attempt_id": "killed",
                "record_count": 1,
                "reason": "no aggregate row; interrupted",
            },
        )
        selected = HealthAuditReader(tmp_path / "health_rollouts.jsonl").select_attempt(10)
        assert len(selected) == 4
        assert {row.attempt_id for row in selected} == {"complete"}
        # Explicit analysis of a partial attempt is available for diagnosis.
        # Automatic selection never returns that incomplete attempt.
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").select_attempt(
            10, "killed"
        )) == 1

    def test_failed_later_aggregate_does_not_hide_a_complete_attempt(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        for row in rows:
            row["attempt_id"] = "complete"
        fixture.write_rows(tmp_path, rows)
        path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(path.read_text())
        aggregate["attempt_id"] = "complete"
        failed = {
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }
        path.write_text(json.dumps(aggregate) + "\n" + json.dumps(failed) + "\n")

        result = HealthAuditReconciler().reconcile(
            tmp_path / "health_rollouts.jsonl", path, 10
        )
        assert result.attempt_id == "complete"
        assert result.discarded_attempts[0]["attempt_id"] == "failed"
        assert result.discarded_attempts[0]["reason"] == "preempted"

    def test_audit_cli_accepts_an_explicit_attempt_id(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        capsys = self.capsys
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        for row in rows:
            row["attempt_id"] = "chosen"
        fixture.write_rows(tmp_path, rows)
        path = tmp_path / "health_metrics.jsonl"
        aggregate = dict(json.loads(path.read_text()), attempt_id="chosen")
        path.write_text(json.dumps(aggregate) + "\n")

        assert main(["audit", "health",
            "--run-dir", str(tmp_path), "--step", "10", "--attempt-id", "chosen"
        ]) == 0
        assert json.loads(capsys.readouterr().out)["attempt_id"] == "chosen"

    def test_payload_flush_failure_rolls_back_before_a_real_retry(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        writer = HealthAuditWriter(tmp_path)
        offsets = {
            path: path.stat().st_size
            for path in (writer.payload_path, writer.records_path)
        }
        payload_open = Path.open
        failed = False

        def fail_first_payload_flush(path, *args, **kwargs):
            handle = payload_open(path, *args, **kwargs)
            nonlocal failed
            if Path(path) == writer.payload_path and "a" in args and not failed:
                failed = True
                original_flush = handle.flush

                def flush():
                    original_flush()
                    raise OSError("transient payload flush failure")

                handle.flush = flush
            return handle

        Path.open = fail_first_payload_flush
        try:
            resumed = HealthRunnerHarness()
            asyncio.run(resumed.runner(audit_writer=writer).run(step=20))
        finally:
            Path.open = payload_open

        assert failed is True
        assert writer.records_path.stat().st_size > offsets[writer.records_path]
        records = HealthAuditReader(writer.records_path).read(step=20)
        reader = HealthAuditReader(writer.records_path)
        assert len(records) == 4
        for record in records:
            for ref in (
                record.question_ref,
                record.solve_text_ref,
                record.scoring_text_ref,
                record.reask_text_ref,
                record.gold_answer_ref,
            ):
                reader.read_text(ref)
        for path in offsets:
            assert path.read_bytes().endswith(b"\n")

    def test_failed_rollback_disables_further_appends(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        writer = HealthAuditWriter(tmp_path)
        record = HealthAuditReader(writer.records_path).read(step=10)[0]
        payload = HealthAuditPayload.create("a partial payload write")
        audit = replace(
            record,
            health_step=20,
            attempt_id="retry",
            payloads=(*record.payloads, payload),
        )
        original_open = Path.open
        failed_write = False
        failed_rollback = False

        def flaky_open(path, *args, **kwargs):
            nonlocal failed_write, failed_rollback
            path = Path(path)
            mode = args[0] if args else kwargs.get("mode", "r")
            if path == writer.payload_path and mode == "r+b" and not failed_rollback:
                failed_rollback = True
                raise OSError("rollback volume unavailable")
            handle = original_open(path, *args, **kwargs)
            if path == writer.payload_path and mode == "a" and not failed_write:
                original_write = handle.write

                def write(data):
                    nonlocal failed_write
                    if not failed_write:
                        failed_write = True
                        original_write(data[:-5])
                        raise OSError("payload disk failed")
                    return original_write(data)

                handle.write = write
            return handle

        Path.open = flaky_open
        try:
            with pytest.raises(OSError, match="payload disk failed"):
                writer.append(20, audit)
            assert writer.broken_reason is not None
            torn = writer.payload_path.read_bytes()
            assert not torn.endswith(b"\n")
            with pytest.raises(OSError, match="rollback failed"):
                writer.append(20, audit)
            assert writer.payload_path.read_bytes() == torn
        finally:
            Path.open = original_open

        # A new process repairs the final torn line before appending again.
        repaired = HealthAuditWriter(tmp_path)
        assert any(
            str(writer.payload_path) in line for line in repaired.torn_final_lines
        )
        assert repaired.payload_path.read_bytes().endswith(b"\n")

    def test_writer_does_not_duplicate_the_same_payload_ref(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        writer = HealthAuditWriter(tmp_path)
        record = HealthAuditReader(writer.records_path).read(step=10)[0]
        payload = HealthAuditPayload.create("one new payload")
        audit = replace(
            record,
            health_step=20,
            attempt_id="retry",
            payloads=(*record.payloads, payload, payload),
        )

        writer.append(20, audit)

        rows = [
            json.loads(line)
            for line in writer.payload_path.read_text(encoding="utf-8").splitlines()
        ]
        assert sum(row["ref"] == payload.ref for row in rows) == 1
        assert HealthAuditReader(writer.records_path).read_text(payload.ref) == (
            "one new payload"
        )

    def test_truncated_aggregate_tail_rejects_complete_audit_rows(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        path = tmp_path / "health_metrics.jsonl"
        path.write_bytes(path.read_bytes()[:-12])

        with pytest.raises(ValueError, match="missing aggregate health row"):
            HealthAuditReconciler().reconcile(
                tmp_path / "health_rollouts.jsonl", path, 10
            )

    def test_metrics_file_without_an_aggregate_requires_explicit_partial_id(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        for row in rows:
            row["attempt_id"] = "partial"
        fixture.write_rows(tmp_path, rows)
        aggregate_path = tmp_path / "health_metrics.jsonl"
        aggregate = json.loads(aggregate_path.read_text())
        aggregate["step"] = 20
        aggregate_path.write_text(json.dumps(aggregate) + "\n")

        reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")
        with pytest.raises(ValueError, match="explicit --attempt-id"):
            reader.select_attempt(10)
        assert len(reader.select_attempt(10, "partial")) == 4

    def test_legacy_and_identified_attempts_cannot_be_merged(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        original = [dict(row) for row in rows]
        for row in rows:
            row["attempt_id"] = "identified"
        fixture.write_rows(tmp_path, rows + original)
        path = tmp_path / "health_metrics.jsonl"
        aggregate = dict(json.loads(path.read_text()), attempt_id="identified")
        path.write_text(json.dumps(aggregate) + "\n")

        with pytest.raises(ValueError, match="unidentified legacy attempt"):
            HealthAuditReconciler().reconcile(
                tmp_path / "health_rollouts.jsonl", path, 10
            )

        explicit = HealthAuditReconciler().reconcile(
            tmp_path / "health_rollouts.jsonl",
            path,
            10,
            attempt_id="identified",
        )
        assert explicit.attempt_id == "identified"
        assert explicit.record_count == 4
        assert {
            item["attempt_id"]: item["reason"]
            for item in explicit.discarded_attempts
        }["legacy-unidentified"] == (
            "unidentified legacy audit rows cannot join the explicit attempt"
        )

    def test_aggregate_only_preserves_attempt_id_and_rejects_audit_errors(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        (tmp_path / "health_rollouts.jsonl").unlink()
        path = tmp_path / "health_metrics.jsonl"
        aggregate = dict(json.loads(path.read_text()), attempt_id="attempt-real")
        path.write_text(json.dumps(aggregate) + "\n")

        result = HealthAuditReconciler().reconcile(
            tmp_path / "health_rollouts.jsonl",
            path,
            10,
            allow_aggregate_only=True,
        )
        assert result.attempt_id == "attempt-real"

        aggregate["data"]["health/audit_error"] = "one rollout was not saved"
        path.write_text(json.dumps(aggregate) + "\n")
        with pytest.raises(ValueError, match="one rollout was not saved"):
            HealthAuditReconciler().reconcile(
                tmp_path / "health_rollouts.jsonl",
                path,
                10,
                allow_aggregate_only=True,
            )

    def test_aggregate_only_failed_attempt_is_not_accepted(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        (tmp_path / "health_rollouts.jsonl").unlink()
        path = tmp_path / "health_metrics.jsonl"
        path.write_text(json.dumps({
            "step": 10,
            "attempt_id": "failed",
            "data": {"health/n": 0, "health/error": "preempted"},
        }) + "\n")

        with pytest.raises(ValueError, match="health attempt is incomplete: preempted"):
            HealthAuditReconciler().reconcile(
                tmp_path / "health_rollouts.jsonl",
                path,
                10,
                allow_aggregate_only=True,
            )

    def test_payload_startup_streaming_never_builds_full_payload_rows(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)


        original = health_audit.JsonlSnapshot
        health_audit.JsonlSnapshot = StreamingJsonl
        try:
            writer = HealthAuditWriter(tmp_path)
        finally:
            health_audit.JsonlSnapshot = original
        assert len(writer.known_payloads) == 13

    def test_unterminated_complete_rows_get_a_newline_and_cut_utf8_is_truncated(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        for name in ("health_rollouts.jsonl", "health_payloads.jsonl"):
            path = tmp_path / name
            path.write_bytes(path.read_bytes().rstrip(b"\n"))
        HealthAuditWriter(tmp_path)
        for name in ("health_rollouts.jsonl", "health_payloads.jsonl"):
            assert (tmp_path / name).read_bytes().endswith(b"\n")
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)) == 4

        (tmp_path / "health_rollouts.jsonl").write_bytes(
            (tmp_path / "health_rollouts.jsonl").read_bytes() + "中文".encode()[:-1]
        )
        writer = HealthAuditWriter(tmp_path)
        assert any("truncated UTF-8" in line for line in writer.torn_final_lines)
        assert len(HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)) == 4

    def test_saved_records_reconcile_every_original_aggregate_metric(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        check = fixture.save(tmp_path)

        reconciliation = HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
        )

        assert reconciliation.status == "matched"
        assert reconciliation.step == 10
        assert reconciliation.record_count == 4
        assert reconciliation.schema_version == HEALTH_AUDIT_SCHEMA_VERSION
        assert reconciliation.differences == {}
        assert reconciliation.recomputed.as_metrics() == check.report.as_metrics()
        assert reconciliation.unavailable_analyses == ()

    def test_aggregate_only_history_reports_insufficient_per_sample_evidence(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)

        reconciliation = HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
            allow_aggregate_only=True,
        )

        # Remove only the new evidence, as in all historical T10 checkpoints.
        (tmp_path / "health_rollouts.jsonl").unlink()
        reconciliation = HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
            allow_aggregate_only=True,
        )

        assert reconciliation.status == "insufficient_evidence"
        assert reconciliation.record_count == 0
        assert reconciliation.recomputed is None
        assert set(reconciliation.unavailable_analyses) == {
            "per_sample",
            "ties",
            "paired",
            "cluster",
        }
        assert "aggregate-only" in reconciliation.message

    def test_aggregate_only_history_is_rejected_by_default(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        (tmp_path / "health_rollouts.jsonl").unlink()

        with pytest.raises(HealthEvidenceUnavailable, match="aggregate-only"):
            HealthAuditReconciler().reconcile(
                audit_path=tmp_path / "health_rollouts.jsonl",
                metrics_path=tmp_path / "health_metrics.jsonl",
                step=10,
            )

    def test_reconciliation_recomputes_correctness_from_persisted_text(self):
        fixture = self.fixture
        for target in ["solve", "gold"]:
            tmp_path = self._make_tmp_path()
            with self.subTest(target=target):
                fixture.save(tmp_path)
                payload_path = tmp_path / "health_payloads.jsonl"
                payloads = [
                    json.loads(line)
                    for line in payload_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                audit = HealthAuditReader(tmp_path / "health_rollouts.jsonl").read(step=10)[0]
                ref = audit.solve_text_ref if target == "solve" else audit.gold_answer_ref
                replacement = None
                for payload in payloads:
                    if payload["ref"] == ref:
                        payload["text"] = (
                            "<think>changed</think><answer>999</answer>"
                            if target == "solve"
                            else "999"
                        )
                        digest = hashlib.sha256(payload["text"].encode("utf-8")).hexdigest()
                        replacement = f"sha256:{digest}"
                        payload["ref"] = replacement
                with payload_path.open("w", encoding="utf-8") as handle:
                    for payload in payloads:
                        handle.write(json.dumps(payload) + "\n")
                rows = fixture.rows(tmp_path)
                field = "solve_text_ref" if target == "solve" else "gold_answer_ref"
                for row in rows:
                    if row[field] == ref:
                        row[field] = replacement
                fixture.write_rows(tmp_path, rows)

                with pytest.raises(ValueError, match="mismatch"):
                    HealthAuditReconciler().reconcile(
                        audit_path=tmp_path / "health_rollouts.jsonl",
                        metrics_path=tmp_path / "health_metrics.jsonl",
                        step=10,
                    )

    def test_reconciliation_recomputes_confidence_from_saved_scoring_text(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        rows = fixture.rows(tmp_path)
        assert rows[0]["confidence_initial"] == 0.8

        replacement = "<confidence>0.1</confidence>"
        replacement_ref = (
            "sha256:" + hashlib.sha256(replacement.encode("utf-8")).hexdigest()
        )
        with (tmp_path / "health_payloads.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ref": replacement_ref, "text": replacement}) + "\n")
        rows[0]["scoring_text_ref"] = replacement_ref
        fixture.write_rows(tmp_path, rows)

        with pytest.raises(ValueError, match="mismatch"):
            HealthAuditReconciler().reconcile(
                audit_path=tmp_path / "health_rollouts.jsonl",
                metrics_path=tmp_path / "health_metrics.jsonl",
                step=10,
            )

    def test_reconciliation_rejects_incomplete_or_mismatched_rollout_sets(self):
        fixture = self.fixture
        for damage in ["missing", "duplicate", "mismatch"]:
            tmp_path = self._make_tmp_path()
            with self.subTest(damage=damage):
                fixture.save(tmp_path)
                rows = fixture.rows(tmp_path)
                if damage == "missing":
                    rows.pop()
                elif damage == "duplicate":
                    rows.append(rows[0])
                else:
                    rows[0]["outcome_train"] = 1 - rows[0]["outcome_train"]
                if damage == "missing":
                    # Keep a syntactically valid but deliberately incomplete snapshot.
                    fixture.write_rows(tmp_path, rows)
                else:
                    fixture.write_rows(tmp_path, rows)

                with pytest.raises(ValueError, match=damage):
                    HealthAuditReconciler().reconcile(
                        audit_path=tmp_path / "health_rollouts.jsonl",
                        metrics_path=tmp_path / "health_metrics.jsonl",
                        step=10,
                    )

    def test_cli_prints_machine_readable_reconciliation_and_needs_no_training(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        capsys = self.capsys
        fixture.save(tmp_path)

        code = main(["audit", "health", "--run-dir", str(tmp_path), "--step", "10"])

        assert code == 0
        output = json.loads(capsys.readouterr().out)
        assert output["status"] == "matched"
        assert output["record_count"] == 4
        assert output["unavailable_analyses"] == []

    def test_reconciliation_rejects_mismatched_provenance_and_confidence_rows(self):
        fixture = self.fixture
        for field, value in [
            ("confidence_initial", 0.1),
            ("scoring_parse_status", "reasked_success"),
            ("run_name", "another-run"),
            ("source_revision", "another-revision"),
            ("source_index", 999),
            ]:
            tmp_path = self._make_tmp_path()
            with self.subTest(field=field, value=value):
                fixture.save(tmp_path)
                rows = fixture.rows(tmp_path)
                rows[0][field] = value
                fixture.write_rows(tmp_path, rows)

                with pytest.raises(ValueError, match="mismatch"):
                    HealthAuditReconciler().reconcile(
                        audit_path=tmp_path / "health_rollouts.jsonl",
                        metrics_path=tmp_path / "health_metrics.jsonl",
                        step=10,
                    )

    def test_payload_hash_mismatch_is_explicit(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        path = tmp_path / "health_payloads.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        rows[0]["text"] = "tampered"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        with pytest.raises(ValueError, match="payload hash mismatch"):
            HealthAuditReconciler().reconcile(
                audit_path=tmp_path / "health_rollouts.jsonl",
                metrics_path=tmp_path / "health_metrics.jsonl",
                step=10,
            )

    def test_cli_is_executable_from_a_source_checkout_without_pytest_imports(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        fixture.save(tmp_path)
        root = Path(__file__).resolve().parents[2]

        completed = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "health", "--run-dir", str(tmp_path), "--step", "10"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["status"] == "matched"

    def test_cli_strict_gate_rejects_aggregate_only_history(self):
        tmp_path = self._make_tmp_path()
        fixture = self.fixture
        capsys = self.capsys
        fixture.save(tmp_path)
        (tmp_path / "health_rollouts.jsonl").unlink()
        args = ["audit", "health", "--run-dir", str(tmp_path), "--step", "10"]

        assert main(args) == 0
        row = json.loads(capsys.readouterr().out)
        assert row["status"] == "insufficient_evidence"
        assert row["recomputed"] is None

        assert main([*args, "--strict-evidence"]) == 2
        error = json.loads(capsys.readouterr().out)
        assert error["status"] == "error"
        assert error["step"] == 10
        assert "aggregate-only" in error["message"]
        assert "recomputed" not in error
