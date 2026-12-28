"""Health replay must use the reward shape recorded in the audit rows.

The shape is a run artifact: replay reconstructs the recorded shape and never
silently recomputes with the current ``CYGNUS_REWARD_SHAPE``. When the
environment disagrees with the record, replay fails with both values.
"""

import pytest

from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.health_reconciliation import (
    HealthAuditReconciler,
    HealthObservationReader,
)
from tests.adapters.test_health_audit import AuditFixture
import unittest
import tempfile
from pathlib import Path


class ReplayEnvironment:
    """Persist one audited health run and control the replay environment."""

    def save(self, tmp_path):
        return AuditFixture().save(tmp_path)

    def set_shape(self, monkeypatch, shape):
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", shape)

    def rows(self, tmp_path):
        return AuditFixture().rows(tmp_path)

    def write_rows(self, tmp_path, rows):
        AuditFixture().write_rows(tmp_path, rows)

    def replay(self, tmp_path):
        """Return the replayed rewards in saved audit order."""
        reader = HealthAuditReader(tmp_path / "health_rollouts.jsonl")
        audits = reader.read(step=10)
        observations, _ = HealthObservationReader().observations(audits, reader)
        return observations, audits

    def reconcile(self, tmp_path):
        return HealthAuditReconciler().reconcile(
            audit_path=tmp_path / "health_rollouts.jsonl",
            metrics_path=tmp_path / "health_metrics.jsonl",
            step=10,
        )


class TestReplayShape(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def _fixture_replay(self):
        return ReplayEnvironment()

    def test_paper_replay_reproduces_the_saved_rewards_bit_for_bit(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        replay = self._fixture_replay()
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        replay.save(tmp_path)

        observations, audits = replay.replay(tmp_path)

        assert [item.reward for item in observations] == [
            audit.reward for audit in audits
        ]
        assert replay.reconcile(tmp_path).status == "matched"

    def test_bimodal_replay_reproduces_the_saved_rewards_bit_for_bit(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        replay = self._fixture_replay()
        replay.set_shape(monkeypatch, "bimodal")
        replay.save(tmp_path)
        audits = replay.rows(tmp_path)
        assert {row["reward_shape"] for row in audits} == {"bimodal"}

        observations, saved = replay.replay(tmp_path)

        assert [item.reward for item in observations] == [
            audit.reward for audit in saved
        ]
        assert replay.reconcile(tmp_path).status == "matched"

    def test_replay_fails_when_the_environment_shape_differs_from_the_record(self):
        for recorded, actual in [("paper", "bimodal"), ("bimodal", "paper")]:
            with self.subTest(recorded=recorded, actual=actual):
                tmp_dir = tempfile.TemporaryDirectory()
                self.addCleanup(tmp_dir.cleanup)
                tmp_path = Path(tmp_dir.name)
                monkeypatch = pytest.MonkeyPatch()
                self.addCleanup(monkeypatch.undo)
                replay = self._fixture_replay()
                monkeypatch.setenv("CYGNUS_REWARD_SHAPE", recorded)
                replay.save(tmp_path)
                replay.set_shape(monkeypatch, actual)

                with pytest.raises(ValueError) as excinfo:
                    replay.reconcile(tmp_path)

                message = str(excinfo.value)
                assert f"recorded={recorded!r}" in message
                assert f"actual={actual!r}" in message

    def test_replay_rejects_rows_that_disagree_on_the_recorded_shape(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        replay = self._fixture_replay()
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        replay.save(tmp_path)
        rows = replay.rows(tmp_path)
        rows[0]["reward_shape"] = "bimodal"
        replay.write_rows(tmp_path, rows)

        with pytest.raises(ValueError) as excinfo:
            replay.reconcile(tmp_path)

        message = str(excinfo.value)
        assert "'paper'" in message
        assert "'bimodal'" in message

    def test_rows_written_before_the_shape_columns_replay_as_the_paper_shape(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        replay = self._fixture_replay()
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        replay.save(tmp_path)
        rows = replay.rows(tmp_path)
        for row in rows:
            for field in ("reward_shape", "gate", "shape_term"):
                del row[field]
        replay.write_rows(tmp_path, rows)

        observations, audits = replay.replay(tmp_path)

        assert [item.reward for item in observations] == [
            audit.reward for audit in audits
        ]
        assert replay.reconcile(tmp_path).status == "matched"

    def test_replay_compares_the_recorded_gate_and_shape_term(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        replay = self._fixture_replay()
        replay.set_shape(monkeypatch, "bimodal")
        replay.save(tmp_path)
        rows = replay.rows(tmp_path)
        rows[0]["gate"] = 0.123
        replay.write_rows(tmp_path, rows)

        with pytest.raises(ValueError) as excinfo:
            replay.reconcile(tmp_path)

        assert "gate" in str(excinfo.value)
