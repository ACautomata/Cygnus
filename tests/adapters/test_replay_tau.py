"""Health replay must verify and use the reward tau recorded in the audit rows.

The bimodal reward depends on tau, the only parameter the pilot scans. Replay
must compare the recorded tau with the environment and fail on a mismatch,
then explicitly replay with the recorded value so a scanned tau is never
silently replaced by the current default.
"""

import pytest

from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.health_reconciliation import HealthObservationReader
from tests.adapters.test_health_audit import AuditFixture


class TauReplay:
    def save(self, tmp_path):
        return AuditFixture().save(tmp_path)

    def rows(self, tmp_path):
        return AuditFixture().rows(tmp_path)

    def replay(self, tmp_path):
        reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")
        audits = reader.read(step=10)
        observations, _ = HealthObservationReader().observations(audits, reader)
        return observations, audits


def test_the_audit_row_records_the_tau_the_bimodal_run_used(tmp_path, monkeypatch):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
    TauReplay().save(tmp_path)

    rows = TauReplay().rows(tmp_path)

    assert {row["reward_tau"] for row in rows} == {0.3}


def test_the_paper_audit_row_records_no_tau(tmp_path, monkeypatch):
    monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
    monkeypatch.delenv("CYGNUS_REWARD_TAU", raising=False)
    TauReplay().save(tmp_path)

    rows = TauReplay().rows(tmp_path)

    assert {row["reward_tau"] for row in rows} == {None}


def test_bimodal_replay_with_the_recorded_tau_reproduces_rewards_bit_for_bit(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
    TauReplay().save(tmp_path)

    observations, audits = TauReplay().replay(tmp_path)

    assert [item.reward for item in observations] == [
        audit.reward for audit in audits
    ]


def test_replay_fails_when_the_environment_tau_differs_from_the_record(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.2")
    TauReplay().save(tmp_path)
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")

    with pytest.raises(ValueError) as excinfo:
        TauReplay().replay(tmp_path)

    message = str(excinfo.value)
    assert "recorded_tau=0.2" in message
    assert "actual_tau=0.3" in message
