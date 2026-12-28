"""Unified CLI seam for T3 reward comparisons."""


import json
import subprocess
import sys
from pathlib import Path
import unittest
import tempfile


ROOT = Path(__file__).resolve().parents[2]


class TestRewardComparisonCli(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def test_unified_cli_runs_every_declared_candidate_and_records_elimination(self):
        tmp_path = self._tmp_path()
        source = ROOT / "examples/audit/reward-comparison-study.json"
        output = tmp_path / "reward-report.json"

        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", "--input", str(source), "--output", str(output), "--reward-comparison"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )

        assert result.returncode == 1, result.stdout + result.stderr
        report = json.loads(output.read_text())
        study = report["reward_comparison"]
        assert study["shared_frozen_distribution"] is True
        assert study["recommendation"] == "keep_paper_reward_no_replacement"
        assert len(study["candidates"]) == 10
        assert all(row["decision"] == "eliminate" for row in study["candidates"] if row["candidate_id"] != "paper_code")
        assert all("conditional" in row and "marginal" in row and "joint_optimum" in row for row in study["candidates"])
        assert all("boundary_rewards" in row and "boundary_gradients" in row for row in study["candidates"])
        assert all("paired_against_paper" in row and "low_rate_monotonicity" in row for row in study["candidates"])
        bimodal = [row for row in study["candidates"] if row["confidence_type"] == "decisive"]
        assert len(bimodal) == 3
        assert all(not row["proper"] for row in bimodal)
        assert study["deterministic_verifier_control"]["accuracy_order_preserved"] is True
        assert study["independent_recomputation_required"] is True
        assert study["randomness"] == "none; deterministic exact enumeration with no resampling"
        assert "common_random_numbers" not in study
        derivation = study["candidate_derivation"]
        assert derivation["baseline"] == "paper_code"
        assert [row["defect_id"] for row in derivation["confirmed_defects"]] == [
            "joint_accuracy_inversion",
            "marginal_to_conditional_bridge_failure",
        ]
        origins = {row["candidate_id"]: row["candidate_origin"] for row in study["candidates"]}
        assert origins["paper_code"] == "baseline"
        assert origins["logarithmic"] == "derived_from_confirmed_defect"
        assert origins["spherical"] == "derived_from_confirmed_defect"
        assert origins["brier_extra_1/5"] == "declaration_extension"
        assert origins["bimodal_tau_1/5"] == "declaration_extension"
        assert all(
            row["decision_reason"] and row["elimination_reason"]
            for row in study["candidates"]
        )

    def test_cli_without_flag_keeps_t2_report_shape(self):
        tmp_path = self._tmp_path()
        output = tmp_path / "t2.json"
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", "--input", str(ROOT / "examples/audit/joint-policy-stochastic-inversion.json"), "--output", str(output)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 1
        assert "reward_comparison" not in json.loads(output.read_text())
