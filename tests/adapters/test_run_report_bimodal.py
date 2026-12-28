"""The run report reads the reward arm and never gates the bimodal arm on AUROC.

ADR-0007 makes Brier / ECE / pooled AUROC report quantities for the bimodal
arm, so the automatically generated report must show them without failing the
run, show which arm it is, and surface the pilot criteria the arm is judged by.
"""

import json

from cygnus.cli.report_rubric_rlcr_run import RunReportCommand
from tests.adapters.test_run_report import RunFixture
import unittest
import tempfile
from pathlib import Path


class ArmRunFixture:
    """A complete run whose frozen environment names one reward arm."""

    def __init__(
        self,
        run_dir,
        arm="b",
        shape="bimodal",
        tau="0.3",
        mode="full",
        steps=234,
    ):
        self.run = RunFixture(run_dir, mode=mode, steps=steps)
        self.arm = arm
        self.shape = shape
        self.tau = tau

    def write_launch_env(self) -> None:
        self.run.write_launch_env()
        path = self.run.run_dir / "launch_env.txt"
        path.write_text(
            path.read_text(encoding="utf-8")
            + f"REWARD_ARM={self.arm}\n"
            + f"REWARD_SHAPE={self.shape}\n"
            + f"REWARD_TAU={self.tau}\n",
            encoding="utf-8",
        )

    def write_reward_summary(self, parse_failure_after: float = 0.005) -> None:
        payload = {
            "n": self.run.steps * 2048,
            "accuracy": 0.3,
            "reward_mean": 0.7,
            "reask_parse_failure_rate_before": 0.02,
            "reask_parse_failure_rate_after": parse_failure_after,
            "reward_shape": self.shape,
            "reward_tau": None if not self.tau else float(self.tau),
            "gate_mean": 0.62,
            "low_confidence_mass": 0.18,
            "low_confidence_accuracy": 0.41,
            "by_step": {
                str(step): {
                    "gate_mean": 0.5 + step / 1000,
                    "low_confidence_mass": 0.2,
                    "low_confidence_accuracy": 0.4,
                }
                for step in range(1, self.run.steps + 1, 10)
            },
        }
        (self.run.run_dir / "reward_summary.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )


class RunReportBimodalScenario:
    def report_of(self, run_dir):
        code = RunReportCommand().run([str(run_dir)])
        assert code == 0
        return json.loads((run_dir / "report.json").read_text(encoding="utf-8"))


scenario = RunReportBimodalScenario()


class TestRunReportBimodal(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_a_low_bimodal_auroc_is_reported_not_failed(self):
        tmp_path = self._tmp_path()
        fixture = ArmRunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health(auroc=0.55, parse_failure_after=0.005)
        fixture.write_reward_summary()
        fixture.run.write_evaluation()

        report = scenario.report_of(tmp_path)
        statuses = {
            item["criterion_id"]: item["status"] for item in report["criteria"]
        }

        assert statuses == {
            "training": "PASS",
            "auroc": "REPORT",
            "pilot": "REPORT",
            "parse": "PASS",
        }
        assert report["overall_status"] == "PASS"

    def test_the_paper_run_keeps_the_auroc_gate(self):
        tmp_path = self._tmp_path()
        fixture = ArmRunFixture(tmp_path, arm="a", shape="paper", tau="")
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health(auroc=0.55, parse_failure_after=0.005)
        fixture.write_reward_summary()
        fixture.run.write_evaluation()

        report = scenario.report_of(tmp_path)

        assert report["overall_status"] == "FAIL"

    def test_the_report_shows_the_arm_and_the_pilot_criteria(self):
        tmp_path = self._tmp_path()
        fixture = ArmRunFixture(tmp_path)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.write_reward_summary()
        fixture.run.write_evaluation()

        scenario.report_of(tmp_path)
        markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
        payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        pilot = {
            item["criterion_id"]: item
            for item in payload["criteria"]
            if item["criterion_id"] == "pilot"
        }["pilot"]

        assert "B 臂" in markdown
        assert "bimodal" in markdown
        assert "pilot 判据" in markdown
        assert "0.6200" in pilot["evidence"]
        assert "0.1800" in pilot["evidence"]
        assert "0.4100" in pilot["evidence"]
        assert "0.3000" in pilot["evidence"]

    def test_the_health_curves_include_the_pilot_panels(self):
        tmp_path = self._tmp_path()
        fixture = ArmRunFixture(tmp_path, arm="a", shape="paper", tau="")
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.write_reward_summary()
        RunReportCommand().run([str(fixture.run.run_dir)])
        paper_svg = (tmp_path / "health_curves.svg").read_text(encoding="utf-8")

        assert "gate mean" not in paper_svg

        bimodal_dir = tmp_path / "bimodal"
        fixture = ArmRunFixture(bimodal_dir)
        fixture.write_launch_env()
        fixture.run.write_training()
        fixture.run.write_health()
        fixture.write_reward_summary()
        RunReportCommand().run([str(bimodal_dir)])
        bimodal_svg = (bimodal_dir / "health_curves.svg").read_text(
            encoding="utf-8"
        )

        assert "gate mean" in bimodal_svg
        assert "low-confidence accuracy" in bimodal_svg
