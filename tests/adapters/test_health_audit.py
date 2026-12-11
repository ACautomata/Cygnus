"""Public behavior of the saved health evidence reader and reconciler."""

import asyncio
import hashlib
import json
from dataclasses import replace

import pytest
from pathlib import Path

from cygnus.adapters.health import HealthMetricsWriter
from cygnus.adapters.health_audit import (
    HEALTH_AUDIT_SCHEMA_VERSION,
    HealthAuditReader,
    HealthAuditWriter,
)
from cygnus.adapters.health_reconciliation import (
    HealthAuditReconciler,
    HealthEvidenceUnavailable,
)
from tests.adapters.test_health import HealthRunnerHarness


class AuditFixture:
    """Run the existing health fakes once and persist both public reports."""

    def save(self, tmp_path):
        harness = HealthRunnerHarness()
        config = harness.config()
        config = replace(config, output_dir=str(tmp_path))
        writer = HealthAuditWriter(tmp_path)
        check = asyncio.run(
            harness.runner(audit_writer=writer).run(step=10)
        )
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
        with (tmp_path / "health_rollouts.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


@pytest.fixture
def fixture():
    return AuditFixture()


def test_saved_records_reconcile_every_original_aggregate_metric(
    tmp_path, fixture
):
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


def test_aggregate_only_history_reports_insufficient_per_sample_evidence(
    tmp_path, fixture
):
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


def test_aggregate_only_history_is_rejected_by_default(tmp_path, fixture):
    fixture.save(tmp_path)
    (tmp_path / "health_rollouts.jsonl").unlink()

    with pytest.raises(HealthEvidenceUnavailable, match="aggregate-only"):
        HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
        )


@pytest.mark.parametrize("target", ["solve", "gold"])
def test_reconciliation_recomputes_correctness_from_persisted_text(
    tmp_path, fixture, target
):
    fixture.save(tmp_path)
    payload_path = tmp_path / "health_payloads.jsonl"
    payloads = [
        json.loads(line)
        for line in payload_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audit = HealthAuditReader(
        tmp_path / "health_rollouts.jsonl"
    ).read(step=10)[0]
    ref = (
        audit.solve_text_ref if target == "solve" else audit.gold_answer_ref
    )
    replacement = None
    for payload in payloads:
        if payload["ref"] == ref:
            payload["text"] = (
                "<think>changed</think><answer>999</answer>"
                if target == "solve"
                else "999"
            )
            digest = hashlib.sha256(
                payload["text"].encode("utf-8")
            ).hexdigest()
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


def test_reconciliation_recomputes_confidence_from_saved_scoring_text(
    tmp_path, fixture
):
    fixture.save(tmp_path)
    reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")
    audit = reader.read(step=10)[0]
    rows = fixture.rows(tmp_path)
    assert rows[0]["confidence_initial"] == 0.8

    payloads = [
        json.loads(line)
        for line in (tmp_path / "health_payloads.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replacement = "<confidence>0.1</confidence>"
    replacement_ref = "sha256:" + hashlib.sha256(
        replacement.encode("utf-8")
    ).hexdigest()
    with (tmp_path / "health_payloads.jsonl").open(
        "a", encoding="utf-8"
    ) as handle:
        handle.write(json.dumps({"ref": replacement_ref, "text": replacement}) + "\n")
    rows[0]["scoring_text_ref"] = replacement_ref
    fixture.write_rows(tmp_path, rows)

    with pytest.raises(ValueError, match="mismatch"):
        HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
        )


@pytest.mark.parametrize("damage", ["missing", "duplicate", "mismatch"])
def test_reconciliation_rejects_incomplete_or_mismatched_rollout_sets(
    tmp_path, fixture, damage
):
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


def test_cli_prints_machine_readable_reconciliation_and_needs_no_training(
    tmp_path, fixture, capsys
):
    from scripts.audit_health import HealthAuditCommand

    fixture.save(tmp_path)

    code = HealthAuditCommand().run(
        ["--run-dir", str(tmp_path), "--step", "10"]
    )

    assert code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "matched"
    assert output["record_count"] == 4
    assert output["unavailable_analyses"] == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("confidence_initial", 0.1),
        ("scoring_parse_status", "reasked_success"),
        ("run_name", "another-run"),
        ("source_revision", "another-revision"),
        ("source_index", 999),
    ],
)
def test_reconciliation_rejects_mismatched_provenance_and_confidence_rows(
    tmp_path, fixture, field, value
):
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


def test_payload_hash_mismatch_is_explicit(tmp_path, fixture):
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


def test_cli_is_executable_from_a_source_checkout_without_pytest_imports(
    tmp_path, fixture
):
    import subprocess
    import sys

    fixture.save(tmp_path)
    script = Path(__file__).resolve().parents[2] / "scripts" / "audit_health.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--run-dir", str(tmp_path), "--step", "10"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "matched"
