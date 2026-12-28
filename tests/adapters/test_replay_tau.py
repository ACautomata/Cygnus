"""Health replay must verify and use the reward tau recorded in the audit rows.

The bimodal reward depends on tau, the only parameter the pilot scans. Replay
must compare the recorded tau with the environment and fail on a mismatch,
then explicitly replay with the recorded value so a scanned tau is never
silently replaced by the current default.
"""


import pytest
from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.health_reconciliation import HealthObservationReader
from cygnus.adapters.verl_reward import (
    RecordedScorer,
    RewardEntryFactory,
)
from cygnus.reward.model import ConfidenceSource, RolloutRecord
from cygnus.cli import main
from tests.adapters.test_health_audit import AuditFixture
import json
import unittest
import tempfile
from pathlib import Path
import io
from contextlib import redirect_stdout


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

    def write_rows(self, tmp_path, rows):
        AuditFixture().write_rows(tmp_path, rows)


class TestReplayTau(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def _monkeypatch(self):
        mp = pytest.MonkeyPatch()
        self.addCleanup(mp.undo)
        return mp

    def test_the_audit_row_records_the_tau_the_bimodal_run_used(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        TauReplay().save(tmp_path)

        rows = TauReplay().rows(tmp_path)

        assert {row["reward_tau"] for row in rows} == {0.3}

    def test_the_paper_audit_row_records_no_tau(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        monkeypatch.delenv("CYGNUS_REWARD_TAU", raising=False)
        TauReplay().save(tmp_path)

        rows = TauReplay().rows(tmp_path)

        assert {row["reward_tau"] for row in rows} == {None}

    def test_bimodal_replay_with_the_recorded_tau_reproduces_rewards_bit_for_bit(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        TauReplay().save(tmp_path)

        observations, audits = TauReplay().replay(tmp_path)

        assert [item.reward for item in observations] == [
            audit.reward for audit in audits
        ]

    def test_replay_fails_when_the_environment_tau_differs_from_the_record(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.2")
        TauReplay().save(tmp_path)
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")

        with pytest.raises(ValueError) as excinfo:
            TauReplay().replay(tmp_path)

        message = str(excinfo.value)
        assert "recorded_tau=0.2" in message
        assert "actual_tau=0.3" in message

    def test_the_recorded_tau_comes_from_the_entry_not_the_environment(self):
        monkeypatch = self._monkeypatch()
        # ``create(tau=...)`` bypasses CYGNUS_REWARD_TAU. The diagnostic must still
        # record the width the reward actually used, or replay would compare the
        # environment with itself and rebuild the wrong gate.
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.2")
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment=(
                "<think>3 + 4 = 7</think><answer>7</answer>"
                "<analysis>Direct.</analysis><confidence>0.8</confidence>"
            ),
            gold_answer="7",
        )

        reward = (
            RewardEntryFactory()
            .create(
                ConfidenceSource.ROLLOUT_TAG,
                RecordedScorer({}),
                shape="bimodal",
                tau=0.3,
            )
            .score_batch([record])
            .entries[0]
        )

        assert reward.diagnostic.reward_tau == pytest.approx(0.3)

    def test_replay_refuses_a_bimodal_row_without_the_recorded_tau(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        TauReplay().save(tmp_path)
        rows = TauReplay().rows(tmp_path)
        del rows[0]["reward_tau"]
        TauReplay().write_rows(tmp_path, rows)

        with pytest.raises(ValueError) as excinfo:
            TauReplay().replay(tmp_path)

        assert "reward tau" in str(excinfo.value)

    def test_replay_refuses_rows_that_disagree_on_the_recorded_tau(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        TauReplay().save(tmp_path)
        rows = TauReplay().rows(tmp_path)
        rows[0]["reward_tau"] = 0.4
        TauReplay().write_rows(tmp_path, rows)

        with pytest.raises(ValueError) as excinfo:
            TauReplay().replay(tmp_path)

        message = str(excinfo.value)
        assert "0.3" in message
        assert "0.4" in message

    def test_the_audit_cli_passes_the_recorded_shape_and_tau_without_the_environment(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        # The replay refuses a process environment that disagrees with the record,
        # so an operator auditing a bimodal arm never has to export the two
        # variables: the flags carry them into the replay factory only.
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        TauReplay().save(tmp_path)
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE")
        monkeypatch.delenv("CYGNUS_REWARD_TAU")

        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            code = main(
                ["audit", "health",
                    "--run-dir",
                    str(tmp_path),
                    "--step",
                    "10",
                    "--reward-shape",
                    "bimodal",
                    "--reward-tau",
                    "0.3",
                ]
            )

        assert code == 0

        assert json.loads(out_buf.getvalue())["status"] == "matched"
