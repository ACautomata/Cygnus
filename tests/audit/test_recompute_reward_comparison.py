"""Independent exact-rational recomputation of the T3 reward comparison."""

import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
RECOMPUTE = ROOT / "proofs/verifiers/recompute_joint_policy.py"
STUDY = ROOT / "examples/audit/reward-comparison-study.json"


class RecomputeRewardComparisonScenario:
    def _report(self, tmp_path: Path) -> Path:
        output = tmp_path / "reward-report.json"
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", "--input", str(STUDY), "--output", str(output), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 1, result.stdout + result.stderr
        return output


scenario = RecomputeRewardComparisonScenario()


class TestRecomputeRewardComparison(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_independent_exact_recomputation_matches_derived_candidate_set(self):
        tmp_path = self._tmp_path()
        report = scenario._report(tmp_path)
        result = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(STUDY), "--report", str(report), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        payload = json.loads(result.stdout)
        assert payload["status"] == "match"
        assert payload["mismatches"] == []
        assert payload["reward_comparison"]["checked_candidates"] == [
            "paper_code",
            "logarithmic",
            "spherical",
            "brier_extra_1/5",
            "brier_extra_1",
            "brier_extra_2",
            "brier_extra_3",
            "bimodal_tau_1/10",
            "bimodal_tau_1/5",
            "bimodal_tau_1",
        ]
        assert payload["reward_comparison"]["confirmed_defects"] == [
            "joint_accuracy_inversion",
            "marginal_to_conditional_bridge_failure",
        ]
        assert payload["reward_comparison"]["lean_grid_witness"] == {
            "accuracy_a": "1/4", "accuracy_b": "2/5",
            "paper_policy_a": "17/16", "paper_policy_b": "27/25",
            "weight1_policy_a": "1", "weight1_policy_b": "24/25",
        }
        assert payload["reward_comparison"]["static_low_rate_witness"] == {
            "rate": "1/4", "zero_rate": "1", "value": "15/16",
        }

    def test_independent_recomputation_rejects_a_tampered_brier_value(self):
        tmp_path = self._tmp_path()
        report = scenario._report(tmp_path)
        payload = json.loads(report.read_text())
        for candidate in payload["reward_comparison"]["candidates"]:
            if candidate["candidate_id"] == "brier_extra_1":
                candidate["joint_optimum"]["expected_reward"] = "1/999"
        report.write_text(json.dumps(payload))
        result = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(STUDY), "--report", str(report), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 1
        checked = json.loads(result.stdout)
        assert checked["status"] == "mismatch"
        assert any("brier_extra_1:joint_optimum:expected_reward" in item for item in checked["mismatches"])

    def test_independent_recomputation_matches_declared_extension_and_exclusion(self):
        tmp_path = self._tmp_path()
        declaration = json.loads(STUDY.read_text(encoding="utf-8"))
        declaration["reward_comparison"]["exclude_candidates"] = ["logarithmic"]
        declaration["reward_comparison"]["extra_candidates"] = [
            {"kind": "brier_extra", "weight": "1/2"}
        ]
        for sibling in (
            "reward-spherical-inversion.json",
            "reward-brier-weight-inversion.json",
            "reward-deterministic-control.json",
        ):
            (tmp_path / sibling).write_bytes((STUDY.parent / sibling).read_bytes())
        modified = tmp_path / "modified-study.json"
        modified.write_text(json.dumps(declaration), encoding="utf-8")
        report = tmp_path / "modified-report.json"
        audit = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", "--input", str(modified), "--output", str(report), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert audit.returncode == 1, audit.stdout + audit.stderr
        payload = json.loads(report.read_text(encoding="utf-8"))
        derivation = payload["reward_comparison"]["candidate_derivation"]
        assert derivation["excluded_candidates"] == [
            {
                "candidate_id": "logarithmic",
                "origin": "derived_from_confirmed_defect",
                "targeted_defect": "joint_accuracy_inversion",
                "reason": "excluded_by_declaration",
            }
        ]
        recomputed = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(modified), "--report", str(report), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert recomputed.returncode == 0, recomputed.stdout + recomputed.stderr
        checked = json.loads(recomputed.stdout)
        assert checked["status"] == "match"
        assert "logarithmic" not in checked["reward_comparison"]["checked_candidates"]
        assert "brier_extra_1/2" in checked["reward_comparison"]["checked_candidates"]
        assert checked["reward_comparison"]["excluded_candidates"] == derivation["excluded_candidates"]

    def test_independent_recomputation_rejects_tampered_candidate_derivation(self):
        tmp_path = self._tmp_path()
        report = scenario._report(tmp_path)
        payload = json.loads(report.read_text(encoding="utf-8"))
        for candidate in payload["reward_comparison"]["candidates"]:
            if candidate["candidate_id"] == "spherical":
                candidate["candidate_origin"] = "baseline"
                candidate["targeted_defect"] = None
        report.write_text(json.dumps(payload), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(STUDY), "--report", str(report), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 1
        checked = json.loads(result.stdout)
        assert checked["status"] == "mismatch"
        assert "spherical:candidate_origin" in checked["mismatches"]
        assert "spherical:targeted_defect" in checked["mismatches"]
