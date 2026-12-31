"""Independent recomputation of T5 exact and Monte Carlo policy trajectories."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

from tests.recompute_dependencies import RecomputeDependencyAudit


ROOT = Path(__file__).resolve().parents[2]
RECOMPUTE = ROOT / "proofs/verifiers/recompute_policy_optimization.py"
EXAMPLE = ROOT / "examples/audit/policy-optimization-low-confidence.json"


class RecomputePolicyOptimizationScenario:
    def _report(self, tmp_path: Path) -> Path:
        output = tmp_path / "low.report.json"
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", "--input", str(EXAMPLE), "--output", str(output)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return output

    def _recompute(self, report: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(EXAMPLE), "--report", str(report)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


scenario = RecomputePolicyOptimizationScenario()


class TestRecomputePolicyOptimization(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_recompute_source_has_no_cygnus_imports(self) -> None:
        assert RecomputeDependencyAudit(ROOT).project_dependencies(RECOMPUTE) == ()

    def test_recompute_matches_checked_in_low_confidence_example(self) -> None:
        tmp_path = self._tmp_path()
        report = scenario._report(tmp_path)
        result = scenario._recompute(report)
        assert result.returncode == 0, result.stdout + result.stderr
        checked = json.loads(result.stdout)
        assert checked["status"] == "match"
        assert checked["mismatches"] == []
        assert checked["checked_arms"] == 8
        assert checked["checked_exact_steps"] == 32
        assert checked["checked_monte_carlo_steps"] == 32
        assert checked["checked_static_optima"] == 8
        assert checked["recommendation"]["choice"] == "candidate_estimator"
        assert checked["recommendation"]["preferred_arm"] == "paper_leave_one_out_exact_expectation"

    def test_recompute_detects_tampered_exact_gradient_and_mc_trajectory(self) -> None:
        tmp_path = self._tmp_path()
        report = scenario._report(tmp_path)
        payload = json.loads(report.read_text(encoding="utf-8"))
        arms = {arm["arm"]["arm_id"]: arm for arm in payload["policy_optimization"]["arms"]}
        arm = arms["paper_leave_one_out_sampled"]
        # Tamper both the exact expectation gradient and the recorded MC next weights.
        arm["exact_reference"]["trace"][1]["gradient_expected"]["correct_low"] = "1/999"
        arm["monte_carlo"]["trace"][0]["next_weights"]["correct_low"] = "1/999"
        report.write_text(json.dumps(payload), encoding="utf-8")

        result = scenario._recompute(report)
        assert result.returncode == 1
        checked = json.loads(result.stdout)
        assert checked["status"] == "mismatch"
        assert any("paper_leave_one_out_sampled" in item for item in checked["mismatches"])
        # Both the exact trace and the Monte Carlo trace must report a mismatch.
        assert any("exact" in item for item in checked["mismatches"])
        assert any(":mc[" in item for item in checked["mismatches"])
