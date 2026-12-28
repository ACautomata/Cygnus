"""The reward-diagnostics write-out points carry the reward shape fields.

The three write-out points are the verl training diagnostics JSONL, the
deferred-scoring evidence JSONL, and the health audit row. They must expose
the same shape fields, take their values from the kernel diagnostic, and keep
every pre-existing field.
"""


import json
import pytest
from cygnus.adapters.deferred_scoring import (
    DeferredRow,
    DeferredScoringEvidence,
    ScoredRow,
)
from cygnus.adapters.health import HealthRolloutResult, HealthSliceEntry
from cygnus.adapters.health_audit import HealthAuditFactory
from cygnus.adapters.verl_reward import (
    RewardDiagnosticsLog,
    RewardDiagnosticsSummary,
    RewardEntryFactory,
    RolloutScoreRecording,
    VerlRolloutRow,
)
from cygnus.reward.model import ConfidenceSource, ParseStatus, RolloutRecord
import unittest
import tempfile
from pathlib import Path


TAGC_SOLVE = (
    "<think>3 + 4 = 7</think><answer>7</answer>"
    "<analysis>The arithmetic is direct.</analysis><confidence>0.8</confidence>"
)


SHAPE_FIELDS = {"reward_shape", "gate", "shape_term", "reward_tau"}


EXISTING_FIELDS = {"brier_term", "reward"}


class ShapeRollout:
    """One rollout record, its kernel reward, and the verl row around it."""

    def record(self) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="g1:0",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment=TAGC_SOLVE,
            gold_answer="7",
        )

    def reward(self, shape: str):
        return (
            RewardEntryFactory()
            .create(ConfidenceSource.ROLLOUT_TAG, shape=shape)
            .score_batch([self.record()])
            .entries[0]
        )

    def row(self) -> VerlRolloutRow:
        return VerlRolloutRow(
            rollout_id="g1:0",
            solve_segment=TAGC_SOLVE,
            question="What is 3 + 4?",
            gold_answer="7",
            group_id="g1",
            index=0,
            session_id=0,
            global_steps=5,
            recording=RolloutScoreRecording(),
            response_length=10,
        )

    def scored_row(self) -> ScoredRow:
        return ScoredRow(
            deferred=DeferredRow(
                row=self.row(),
                messages=(
                    {"role": "system", "content": "system prompt"},
                    {"role": "user", "content": "\n\nPROBLEM: 3 + 4\n\n"},
                ),
                trainer_step=5,
                dataloader_step=4,
                solve_weight_step=3,
                solve_weight_step_max=3,
                response_length=10,
            ),
            recording=RolloutScoreRecording(
                score_text="<confidence>0.8</confidence>",
                parse_status=ParseStatus.SUCCESS.value,
                scoring_elapsed_s=1.5,
                scoring_generate_s=1.2,
                scoring_completion_tokens=20,
            ),
            weight_step=4,
            reask_weight_step=None,
        )

    def health_audit(self, reward):
        result = HealthRolloutResult(
            record=self.record(),
            recording=RolloutScoreRecording(
                score_text="<confidence>0.8</confidence>",
                parse_status=ParseStatus.SUCCESS.value,
            ),
            answer_length_tokens=10,
            solve_generate_s=1.0,
            scoring_generate_s=1.2,
            error=None,
            solve_finish_reason="stop",
            solve_weight_step=3,
        )
        entry = HealthSliceEntry(
            slice_index=0,
            source_index=0,
            question="What is 3 + 4?",
            gold_answer="7",
            prompt=({"role": "user", "content": "q"},),
        )
        return (
            HealthAuditFactory()
            .build(5, entry, 0, result, reward, "run", "rev", "attempt")
        )


class ThreeWriteOutPoints:
    """Persist the same reward through every diagnostics write-out point."""

    def __init__(self, tmp_path):
        self.rollout = ShapeRollout()
        self.tmp_path = tmp_path

    def payloads(self, shape: str) -> dict[str, dict[str, object]]:
        reward = self.rollout.reward(shape)
        diagnostics_path = self.tmp_path / f"verl-{shape}" / "d.jsonl"
        RewardDiagnosticsLog(diagnostics_path).append(
            [self.rollout.row()], [reward]
        )
        evidence_path = self.tmp_path / f"deferred-{shape}" / "e.jsonl"
        DeferredScoringEvidence(evidence_path).append(
            [self.rollout.scored_row()], [reward]
        )
        audit = self.rollout.health_audit(reward)
        return {
            "verl": json.loads(
                diagnostics_path.read_text(encoding="utf-8").splitlines()[0]
            ),
            "deferred": json.loads(
                evidence_path.read_text(encoding="utf-8").splitlines()[0]
            ),
            "health": audit.as_row(),
        }


class FactoryEnvironment:
    """Runs the factory under one explicit environment."""

    def create(self, monkeypatch, shape=None, tau=None):
        monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        monkeypatch.delenv("CYGNUS_REWARD_TAU", raising=False)
        if shape is not None:
            monkeypatch.setenv("CYGNUS_REWARD_SHAPE", shape)
        if tau is not None:
            monkeypatch.setenv("CYGNUS_REWARD_TAU", tau)
        return RewardEntryFactory().create(ConfidenceSource.ROLLOUT_TAG)


class RewardShapeDiagnosticsScenario:
    def summary_rows(self):
        return [
            {
                "group_id": "g1",
                "global_steps": 5,
                "parse_status": "not_applicable",
                "format": 1,
                "outcome": 0,
                "confidence": 0.2,
                "brier_term": 0.04,
                "reward": 0.52,
                "gate": 0.1,
                "shape_term": -0.1,
                "reward_shape": "bimodal",
                "reward_tau": 0.2,
            },
            {
                "group_id": "g1",
                "global_steps": 5,
                "parse_status": "not_applicable",
                "format": 1,
                "outcome": 1,
                "confidence": 0.35,
                "brier_term": 0.4225,
                "reward": 1.1,
                "gate": None,
                "shape_term": None,
                "reward_shape": "bimodal",
                "reward_tau": 0.2,
            },
            {
                "group_id": "g2",
                "global_steps": 6,
                "parse_status": "not_applicable",
                "format": 1,
                "outcome": 1,
                "confidence": 0.8,
                "brier_term": 0.96,
                "reward": 1.48,
                "gate": 0.9,
                "shape_term": 0.1,
                "reward_shape": "bimodal",
                "reward_tau": 0.2,
            },
            {
                "group_id": "g2",
                "global_steps": 6,
                "parse_status": "not_applicable",
                "format": 0,
                "outcome": 0,
                "confidence": None,
                "brier_term": 0.0,
                "reward": 0.0,
                "gate": None,
                "shape_term": None,
                "reward_shape": "bimodal",
                "reward_tau": 0.2,
            },
        ]


scenario = RewardShapeDiagnosticsScenario()


class TestRewardShapeDiagnostics(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def _monkeypatch(self):
        mp = pytest.MonkeyPatch()
        self.addCleanup(mp.undo)
        return mp

    def test_three_write_out_points_share_the_shape_fields(self):
        for shape in ('paper', 'bimodal'):
            with self.subTest(shape=shape):
                    tmp_path = self._tmp_path()
                    payloads = ThreeWriteOutPoints(tmp_path).payloads(shape)

                    for name, payload in payloads.items():
                        assert SHAPE_FIELDS <= set(payload), name
                        assert EXISTING_FIELDS <= set(payload), name
                        assert payload["reward_shape"] == shape, name

                    for field in SHAPE_FIELDS:
                        values = {name: payload[field] for name, payload in payloads.items()}
                        assert len(set(values.values())) == 1, values

    def test_paper_write_out_leaves_the_shape_terms_unset_and_keeps_the_reward(self):
        tmp_path = self._tmp_path()
        payloads = ThreeWriteOutPoints(tmp_path).payloads("paper")

        for name, payload in payloads.items():
            assert payload["gate"] is None, name
            assert payload["shape_term"] is None, name
            assert payload["reward"] == pytest.approx(1.48), name

        assert payloads["verl"]["format"] == 1
        assert payloads["verl"]["outcome"] == 1
        assert payloads["verl"]["confidence"] == pytest.approx(0.8)
        assert payloads["verl"]["parse_status"] == ParseStatus.SUCCESS.value
        assert payloads["deferred"]["format"] == 1
        assert payloads["deferred"]["outcome"] == 1
        assert payloads["deferred"]["confidence"] == pytest.approx(0.8)
        assert (
            payloads["deferred"]["kernel_parse_status"]
            == ParseStatus.SUCCESS.value
        )
        assert payloads["health"]["format_valid"] is True
        assert payloads["health"]["outcome_train"] == 1
        assert payloads["health"]["confidence_final"] == pytest.approx(0.8)
        assert payloads["health"]["brier_term"] == pytest.approx(0.96)

    def test_bimodal_write_out_records_the_gate_and_the_shape_term(self):
        tmp_path = self._tmp_path()
        payloads = ThreeWriteOutPoints(tmp_path).payloads("bimodal")

        for name, payload in payloads.items():
            assert payload["gate"] == pytest.approx(0.874373, abs=1e-6), name
            assert payload["shape_term"] == pytest.approx(
                -0.080502, abs=1e-6
            ), name
            assert payload["reward"] == pytest.approx(1.399498, abs=1e-6), name
            assert payload["brier_term"] == pytest.approx(0.96), name

    def test_health_audit_round_trips_the_shape_fields(self):
        tmp_path = self._tmp_path()
        rollout = ShapeRollout()
        reward = rollout.reward("bimodal")

        row = rollout.health_audit(reward).as_row()

        assert row["reward_shape"] == "bimodal"
        assert row["gate"] == pytest.approx(0.874373, abs=1e-6)
        assert row["shape_term"] == pytest.approx(-0.080502, abs=1e-6)

    def test_factory_defaults_to_the_paper_shape_and_tau_two_tenths(self):
        monkeypatch = self._monkeypatch()
        entry = FactoryEnvironment().create(monkeypatch)

        assert entry.config.reward_shape is not None
        assert entry.config.reward_shape.value == "paper"
        assert entry.config.reward_tau == 0.2

    def test_factory_reads_the_shape_from_the_environment(self):
        monkeypatch = self._monkeypatch()
        entry = FactoryEnvironment().create(monkeypatch, shape="bimodal")

        assert entry.config.reward_shape.value == "bimodal"

    def test_factory_reads_tau_from_the_environment(self):
        monkeypatch = self._monkeypatch()
        entry = FactoryEnvironment().create(monkeypatch, tau="0.3")

        assert entry.config.reward_tau == 0.3

    def test_factory_is_backward_compatible_with_positional_arguments(self):
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")

        entry = RewardEntryFactory().create(
            ConfidenceSource.ROLLOUT_TAG, None, shape="paper"
        )

        assert entry.config.reward_shape.value == "paper"

    def test_factory_rejects_an_unknown_shape_and_names_the_variable(self):
        monkeypatch = self._monkeypatch()
        with pytest.raises(ValueError) as excinfo:
            FactoryEnvironment().create(monkeypatch, shape="banana")

        message = str(excinfo.value)
        assert "CYGNUS_REWARD_SHAPE" in message
        assert "banana" in message

    def test_factory_rejects_an_unparseable_tau_and_names_the_variable(self):
        monkeypatch = self._monkeypatch()
        with pytest.raises(ValueError) as excinfo:
            FactoryEnvironment().create(monkeypatch, tau="wide")

        message = str(excinfo.value)
        assert "CYGNUS_REWARD_TAU" in message
        assert "wide" in message

    def test_factory_keeps_the_bimodal_without_confidence_error(self):
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")

        with pytest.raises(ValueError) as excinfo:
            RewardEntryFactory().create(ConfidenceSource.NONE)

        message = str(excinfo.value)
        assert "bimodal" in message
        assert "none" in message

    def test_summary_reports_the_pilot_shape_and_low_confidence_criteria(self):
        tmp_path = self._tmp_path()
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in scenario.summary_rows()) + "\n",
            encoding="utf-8",
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["gate_mean"] == pytest.approx(0.5)
        assert summary["low_confidence_mass"] == pytest.approx(2 / 3)
        assert summary["low_confidence_accuracy"] == pytest.approx(0.5)

    def test_summary_reports_the_criteria_per_step(self):
        tmp_path = self._tmp_path()
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in scenario.summary_rows()) + "\n",
            encoding="utf-8",
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["by_step"]["6"]["gate_mean"] == pytest.approx(0.9)
        assert summary["by_step"]["6"]["low_confidence_mass"] == pytest.approx(0.0)
        assert summary["by_step"]["6"]["low_confidence_accuracy"] is None
        assert summary["by_step"]["5"]["gate_mean"] == pytest.approx(0.1)
        assert summary["by_step"]["5"]["low_confidence_mass"] == pytest.approx(1.0)
        assert summary["by_step"]["5"]["low_confidence_accuracy"] == pytest.approx(0.5)

    def test_summary_of_an_empty_run_keeps_the_pilot_keys(self):
        tmp_path = self._tmp_path()
        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["gate_mean"] is None
        assert summary["low_confidence_mass"] is None
        assert summary["low_confidence_accuracy"] is None

    def test_summary_records_the_shape_and_tau_of_the_run(self):
        tmp_path = self._tmp_path()
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in scenario.summary_rows()) + "\n",
            encoding="utf-8",
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["reward_shape"] == "bimodal"
        assert summary["reward_tau"] == pytest.approx(0.2)
        assert summary["reward_shape_counts"] == {"bimodal": 4}

    def test_summary_refuses_to_pool_rows_from_two_reward_shapes(self):
        tmp_path = self._tmp_path()
        rows = scenario.summary_rows()
        rows[1]["reward_shape"] = "paper"
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError) as excinfo:
            RewardDiagnosticsSummary(tmp_path).compute()

        message = str(excinfo.value)
        assert "bimodal" in message
        assert "paper" in message

    def test_summary_refuses_to_pool_rows_from_two_taus(self):
        tmp_path = self._tmp_path()
        rows = scenario.summary_rows()
        rows[0]["reward_tau"] = 0.3
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError) as excinfo:
            RewardDiagnosticsSummary(tmp_path).compute()

        assert "tau" in str(excinfo.value)

    def test_summary_reads_rows_written_before_the_shape_columns_as_paper(self):
        tmp_path = self._tmp_path()
        rows = scenario.summary_rows()
        for row in rows:
            for field in ("reward_shape", "gate", "shape_term", "reward_tau"):
                del row[field]
        (tmp_path / "reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        summary = RewardDiagnosticsSummary(tmp_path).compute()

        assert summary["reward_shape"] == "paper"
        assert summary["reward_tau"] is None
        assert summary["reward_shape_counts"] == {"paper": 4}
        assert summary["gate_mean"] is None

    def test_the_verl_diagnostics_row_records_the_tau_the_entry_used(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
        rollout = ShapeRollout()
        path = tmp_path / "d.jsonl"
        RewardDiagnosticsLog(path).append(
            [rollout.row()], [rollout.reward("bimodal")]
        )

        row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

        assert row["reward_tau"] == pytest.approx(0.3)
