"""The run report recognizes the rubric-rlcr-st arm.

The st arm is not judged by the old arm's three acceptance criteria. Its
report names the arm, rubric version, prompt hash, the segment telemetry path,
and the evidence gaps that remain until the training pilot validates the joint
segment loss integration. The old arm's report stays unchanged.
"""


import json
from cygnus.adapters.scoring_arm_run_report import ScoringArmRunReport
from cygnus.cli.report_rubric_rlcr_run import RunReportCommand
from tests.adapters.test_run_report import RunFixture
import unittest
import pytest
import tempfile
from pathlib import Path


TELEMETRY_FILE = "segment_update_telemetry.jsonl"


PRODUCTION_PATH = "cygnus/adapters/scoring_arm_run_report.py"


class ScoringArmRunFixture:
    """A run whose frozen environment selects the rubric-rlcr-st arm."""

    def __init__(
        self,
        run_dir,
        rubric_version="reflective-v2",
        prompt_hash="abc123template",
        mode="full",
        steps=234,
    ):
        self.run = RunFixture(run_dir, mode=mode, steps=steps)
        self.rubric_version = rubric_version
        self.prompt_hash = prompt_hash

    def write_launch_env(self) -> None:
        self.run.write_launch_env()
        path = self.run.run_dir / "launch_env.txt"
        path.write_text(
            path.read_text(encoding="utf-8")
            + "SCORING_ARM=rubric-rlcr-st\n"
            + f"RUBRIC_VERSION={self.rubric_version}\n"
            + f"SCORING_PROMPT_HASH={self.prompt_hash}\n"
            + "SCORING_TEMPERATURE=0.7\n"
            + "SCORING_TOP_P=1.0\n"
            + "SCORING_LOSS_WEIGHT=1.0\n"
            + "SEGMENT_LOSS_MODE=joint_token_mean\n"
            + "SEGMENT_LOSS_INTEGRATION=pilot_validation_required\n"
            + f"DIAG_DIR={self.run.run_dir / 'reward_diagnostics'}\n",
            encoding="utf-8",
        )

    def write_segment_telemetry(self, gradient_norm: bool = True) -> None:
        directory = self.run.run_dir / "reward_diagnostics"
        directory.mkdir(parents=True, exist_ok=True)
        metrics = {
            "segment/solve/rows": 2048,
            "segment/scoring/rows": 2048,
            "segment/solve/gradient_norm_status": (
                "available" if gradient_norm else "unavailable"
            ),
            "segment/scoring/gradient_norm_status": (
                "available" if gradient_norm else "unavailable"
            ),
        }
        if gradient_norm:
            metrics["segment/solve/gradient_norm"] = 0.5
            metrics["segment/scoring/gradient_norm"] = 0.25
        records = [
            {
                "event": "expanded_batch",
                "actor_joint_loss_integration": "pilot_validation_required",
                "loss_mode": "joint_token_mean",
                "rows": 4096,
                "missing_pairs": [],
                "segments": {"solve": 2048, "scoring": 2048},
            },
            {
                "event": "update_plan",
                "actor_joint_loss_integration": "pilot_validation_required",
                "loss_mode": "joint_token_mean",
                "metrics": metrics,
            },
        ]
        if gradient_norm:
            records.append(
                {
                    "event": "segment_gradient",
                    "scope": "pre_clip_full_parameter_microbatch_accumulated",
                    "partition_id": "train",
                    "global_step": 1,
                    "dp_size": 1,
                    "rank": 0,
                    "metrics": {
                        "segment/solve/gradient_norm": 0.5,
                        "segment/scoring/gradient_norm": 0.25,
                        "segment/joint/gradient_norm": 0.6,
                        "segment/solve/gradient_norm_status": "available",
                        "segment/scoring/gradient_norm_status": "available",
                    },
                }
            )
        (directory / TELEMETRY_FILE).write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def write_reward_diagnostics(self) -> None:
        directory = self.run.run_dir / "reward_diagnostics"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "segment-reward-diagnostics-123.jsonl").write_text(
            json.dumps({"reward": 0.5, "segment_type": "scoring"}) + "\n",
            encoding="utf-8",
        )


class ScoringArmRunReportFixture:
    """Deterministic construction for this module's external-contract tests."""

    def report_of(self, run_dir):
        code = RunReportCommand().run([str(run_dir)])
        assert code == 0
        return json.loads((run_dir / "report.json").read_text(encoding="utf-8"))


class TestScoringArmRunReport(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def _monkeypatch(self):
        mp = pytest.MonkeyPatch()
        self.addCleanup(mp.undo)
        return mp

    def test_the_st_arm_report_names_provenance_and_telemetry(self):
        tmp_path = self._tmp_path()
        fixture = ScoringArmRunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.run.write_reward_summary()

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        assert report["scoring_arm"] == "rubric-rlcr-st"
        assert report["rubric_version"] == "reflective-v2"
        assert report["prompt_hash"] == "abc123template"
        assert report["scoring_temperature"] == "0.7"
        assert report["scoring_top_p"] == "1.0"
        assert report["scoring_loss_weight"] == "1.0"
        assert report["segment_loss_mode"] == "joint_token_mean"
        assert report["segment_loss_integration"] == "pilot_validation_required"
        telemetry = report["segment_telemetry"]
        assert telemetry["path"].endswith(
            f"reward_diagnostics/{TELEMETRY_FILE}"
        )
        assert telemetry["exists"] is False
        assert telemetry["records"] == 0
        assert report["overall_status"] == "INCOMPLETE"
        gaps = " ".join(report["evidence_gaps"])
        assert "pilot_validation_required" in gaps
        assert "segment update telemetry" in gaps
        # The old arm's three criteria are not applied to the st arm.
        assert "criteria" not in report
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "rubric-rlcr-st" in markdown
        assert "reflective-v2" in markdown
        assert "abc123template" in markdown
        assert f"reward_diagnostics/{TELEMETRY_FILE}" in markdown
        assert "证据缺口" in markdown
        assert "三条成立判据" not in markdown

    def test_the_st_arm_report_reads_segment_telemetry_and_its_evidence_gaps(self):
        tmp_path = self._tmp_path()
        fixture = ScoringArmRunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.run.write_reward_summary()
        fixture.write_segment_telemetry(gradient_norm=True)
        fixture.write_reward_diagnostics()

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        telemetry = report["segment_telemetry"]
        assert telemetry["exists"] is True
        assert telemetry["records"] == 3
        assert telemetry["expanded_batches"] == 1
        assert telemetry["update_plans"] == 1
        assert telemetry["gradient_norm_available"] is True
        assert telemetry["direct_gradient_available"] is True
        assert telemetry["direct_gradient_records"] == 1
        assert telemetry["direct_gradient_steps"] == [1]
        assert report["reward_diagnostics"]["files"] == 1
        assert report["reward_diagnostics"]["rows"] == 1
        gaps = " ".join(report["evidence_gaps"])
        assert "pilot_validation_required" in gaps
        assert "no segment update telemetry" not in gaps
        assert "gradient norm" not in gaps
        assert "direct gradient" not in gaps
        assert "no reward diagnostics" not in gaps
        assert report["overall_status"] == "INCOMPLETE"

    def test_the_st_arm_report_reports_a_missing_gradient_norm_evidence_gap(self):
        tmp_path = self._tmp_path()
        fixture = ScoringArmRunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.run.write_reward_summary()
        fixture.write_segment_telemetry(gradient_norm=False)

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        assert report["segment_telemetry"]["gradient_norm_available"] is False
        assert "gradient norm" in " ".join(report["evidence_gaps"])
        assert report["segment_telemetry"]["direct_gradient_available"] is False

    def test_the_old_arm_report_keeps_its_three_criteria(self):
        tmp_path = self._tmp_path()
        fixture = RunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.write_training()
        fixture.write_health()
        fixture.write_reward_summary()

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        assert "scoring_arm" not in report
        assert {item["criterion_id"] for item in report["criteria"]} == {
            "training",
            "auroc",
            "parse",
        }
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        assert "三条成立判据" in markdown
        assert "证据缺口" not in markdown

    def test_the_st_arm_is_detected_from_the_ambient_arm_when_frozen_env_lacks_it(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        fixture = ScoringArmRunFixture(tmp_path)
        fixture.write_launch_env()
        path = tmp_path / "launch_env.txt"
        path.write_text(
            "".join(
                line + "\n"
                for line in path.read_text(encoding="utf-8").splitlines()
                if not line.startswith("SCORING_ARM=")
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("SCORING_ARM", "rubric-rlcr-st")

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        assert report["scoring_arm"] == "rubric-rlcr-st"
        assert "criteria" not in report

    def test_update_plan_norms_do_not_count_as_direct_patched_actor_evidence(self):
        tmp_path = self._tmp_path()
        fixture = ScoringArmRunFixture(tmp_path)
        fixture.write_launch_env()
        path = tmp_path / "launch_env.txt"
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                "EXPERIMENT_MODE=full", "EXPERIMENT_MODE=st-pilot"
            )
            + "ST_PILOT=1\nST_GRADIENT_PILOT=1\n",
            encoding="utf-8",
        )
        fixture.run.write_training()
        fixture.run.write_reward_summary()
        fixture.write_segment_telemetry(gradient_norm=True)
        telemetry_path = (
            tmp_path / "reward_diagnostics" / TELEMETRY_FILE
        )
        records = [json.loads(line) for line in telemetry_path.read_text().splitlines()]
        records = [record for record in records if record["event"] != "segment_gradient"]
        telemetry_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

        report = ScoringArmRunReportFixture().report_of(tmp_path)

        assert report["segment_telemetry"]["gradient_norm_available"] is True
        assert report["segment_telemetry"]["direct_gradient_available"] is False
        assert "direct gradient" in " ".join(report["evidence_gaps"])

    def test_frozen_arm_takes_priority_over_process_environment(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        monkeypatch.setenv("SCORING_ARM", "other")
        ScoringArmRunFixture(tmp_path).write_launch_env()
        assert ScoringArmRunReport.applies(tmp_path)
