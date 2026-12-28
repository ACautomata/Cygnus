"""End-to-end CLI tests for the T4 frozen-rollout estimator comparison.

All expected rationals come from the independent enumeration recorded outside
the repository in ``derive_cli.py`` (no cygnus imports).
"""

from __future__ import annotations

import unittest
import tempfile
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from tests.recompute_dependencies import RecomputeDependencyAudit

ROOT = Path(__file__).resolve().parents[2]
RECOMPUTE = ROOT / "proofs" / "verifiers" / "recompute_estimator_study.py"


class EstimatorStudyCliScenario:
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def write_json(self, path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def base_claim(self, witness_id: str) -> dict[str, object]:
        return {
            "schema_version": 1,
            "witness_id": witness_id,
            "information_state": {
                "id": "F_solve",
                "sigma_algebra": "sigma(solve_segment)",
                "contains": ["solve_segment"],
                "excludes": ["latent_correctness"],
            },
            "environment": {
                "kind": "deterministic_verifier",
                "latent_correctness_symbol": "c_det(F_solve)",
                "verifier": {
                    "kind": "deterministic_exact_match",
                    "mapping": {"y1": 1, "y0": 0},
                },
            },
            "joint_distribution": [
                {
                    "solve_segment": "y1",
                    "confidence": {"kind": "deterministic_scoring", "value": "1"},
                    "weight": "1/2",
                },
                {
                    "solve_segment": "y0",
                    "confidence": {"kind": "deterministic_scoring", "value": "0"},
                    "weight": "1/2",
                },
            ],
            "reward": {"kind": "paper_code", "format_valid": True},
            "claims": [],
        }

    def atom(self, segment: str, score: str, weight: str, law: list[tuple[str, str]]) -> dict[str, object]:
        return {
            "solve_segment": segment,
            "log_prob_score": score,
            "weight": weight,
            "confidence_law": [{"value": value, "weight": w} for value, w in law],
        }

    def det_baseline_claim(self) -> dict[str, object]:
        claim = self.base_claim("t4-det-baseline")
        claim["estimator_study"] = {
            "group_size": 2,
            "policy_atoms": [
                self.atom("y1", "1", "3/8", [("3/4", "1")]),
                self.atom("y1", "1", "1/8", [("1/4", "1")]),
                self.atom("y0", "-1", "1/8", [("1/4", "1")]),
                self.atom("y0", "-1", "3/8", [("3/4", "1")]),
            ],
            "weighted_baselines": [
                {"id": "uniform", "kind": "uniform"},
                {"id": "segment", "kind": "segment", "weights": {"y1": "2", "y0": "1"}},
                {"id": "confidence", "kind": "confidence"},
            ],
        }
        return claim

    def rb_claim(self) -> dict[str, object]:
        claim = self.base_claim("t4-det-rao-blackwell")
        claim["estimator_study"] = {
            "group_size": 2,
            "policy_atoms": [
                self.atom("y1", "1", "1/2", [("3/4", "1/2"), ("1/4", "1/2")]),
                self.atom("y0", "-1", "1/2", [("3/4", "1/2"), ("1/4", "1/2")]),
            ],
            "monte_carlo_replicates": 128,
            "monte_carlo_seed": 7,
        }
        return claim

    def arms_by_id(self, report: dict[str, object]) -> dict[str, dict[str, object]]:
        return {arm["arm_id"]: arm for arm in report["estimator_study"]["arms"]}


scenario = EstimatorStudyCliScenario()


class TestEstimatorStudyCli(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_cli_runs_three_baselines_and_weighted_arms_on_one_frozen_sample(self):
        tmp_path = self._tmp_path()
        claim_path = scenario.write_json(tmp_path / "study.json", scenario.det_baseline_claim())
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["estimator_study"]
        assert Fraction(study["target_gradient"]) == Fraction(5, 16)
        assert study["deterministic_verifier_calls"] == 2
        arms = scenario.arms_by_id(report)
        assert set(arms) == {
            "self_inclusive", "scale_compensated", "leave_one_out",
            "weighted_uniform", "weighted_segment", "weighted_confidence",
        }
        assert Fraction(arms["self_inclusive"]["expected_gradient"]) == Fraction(5, 32)
        assert Fraction(arms["self_inclusive"]["bias"]) == Fraction(-5, 32)
        assert Fraction(arms["self_inclusive"]["gradient_second_moment"]) == Fraction(53, 1024)
        assert Fraction(arms["self_inclusive"]["gradient_variance"]) == Fraction(7, 256)
        assert Fraction(arms["self_inclusive"]["squared_signal_to_noise"]) == Fraction(25, 28)

        assert Fraction(arms["leave_one_out"]["expected_gradient"]) == Fraction(5, 16)
        assert Fraction(arms["leave_one_out"]["bias"]) == 0
        assert Fraction(arms["leave_one_out"]["gradient_variance"]) == Fraction(7, 64)

        scaled = arms["scale_compensated"]
        assert Fraction(scaled["expected_gradient"]) == 0
        assert scaled["is_zero_signal"] is True
        assert scaled["unbiasedness_status"] == "scale_mismatch"

        weighted = arms["weighted_confidence"]
        assert Fraction(weighted["expected_gradient"]) == Fraction(39, 256)
        assert Fraction(weighted["bias"]) == Fraction(-41, 256)
        diagnostics = weighted["weighted_diagnostics"]
        assert Fraction(diagnostics["E_baseline_times_mean_score"]) == Fraction(41, 256)
        assert diagnostics["cross_condition_holds"] is False
        assert arms["weighted_uniform"]["expected_gradient"] == arms["self_inclusive"]["expected_gradient"]

        recommendation = study["recommendation"]
        assert recommendation["preferred_arm"] == "leave_one_out"
        assert recommendation["verdict"] == "estimator_change_recommended"
        assert "零信号" in recommendation["rationale"]
        assert "scale_compensated" in recommendation["rationale"]
        # Human-readable output reports gradient moments, not just reward variance.
        assert "E[G]=" in result.stdout
        assert "SNR²" in result.stdout
        assert "估计器首选" in result.stdout

    def test_cli_compares_sampled_confidence_with_exact_expectation(self):
        tmp_path = self._tmp_path()
        claim_path = scenario.write_json(tmp_path / "rb.json", scenario.rb_claim())
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        arms = scenario.arms_by_id(report)
        assert set(arms) == {
            "self_inclusive", "scale_compensated", "leave_one_out",
            "self_inclusive_exact_confidence", "leave_one_out_exact_confidence",
        }
        sampled = arms["self_inclusive"]
        exact = arms["self_inclusive_exact_confidence"]
        assert Fraction(sampled["expected_gradient"]) == Fraction(1, 8)
        assert Fraction(sampled["gradient_variance"]) == Fraction(5, 256)
        assert Fraction(exact["expected_gradient"]) == Fraction(1, 8)
        assert Fraction(exact["gradient_variance"]) == Fraction(1, 64)
        assert Fraction(exact["conditional_variance"]) == Fraction(1, 256)
        assert Fraction(exact["conditional_variance_share"]) == Fraction(1, 5)
        assert Fraction(exact["squared_signal_to_noise"]) == 1
        loo_exact = arms["leave_one_out_exact_confidence"]
        assert Fraction(loo_exact["expected_gradient"]) == Fraction(1, 4)
        assert Fraction(loo_exact["gradient_variance"]) == Fraction(1, 16)
        assert Fraction(loo_exact["conditional_variance_share"]) == Fraction(1, 5)
        assert "Rao–Blackwell" in result.stdout

        monte_carlo = {row["arm_id"]: row for row in report["estimator_study"]["monte_carlo"]}
        assert set(monte_carlo) == {
            "self_inclusive", "leave_one_out",
            "self_inclusive_exact_confidence", "leave_one_out_exact_confidence",
        }
        for row in monte_carlo.values():
            assert row["replicates"] == 128
            assert Fraction(row["variance_of_estimator"]) >= 0
            assert "replicates" in row["budget_note"]
        assert Fraction(monte_carlo["self_inclusive_exact_confidence"]["conditional_variance_share"]) == Fraction(1, 5)
        # Common random numbers: all MC arms share one seed and one replicate budget.
        assert len({row["replicates"] for row in monte_carlo.values()}) == 1

    def test_cli_zero_variance_group_is_not_reported_as_an_improvement(self):
        tmp_path = self._tmp_path()
        claim = scenario.base_claim("t4-zero-variance")
        claim["joint_distribution"] = [
            {
                "solve_segment": "y1",
                "confidence": {"kind": "deterministic_scoring", "value": "1/2"},
                "weight": "1",
            }
        ]
        claim["estimator_study"] = {
            "group_size": 2,
            "policy_atoms": [scenario.atom("y1", "1", "1", [("1/2", "1")])],
        }
        claim_path = scenario.write_json(tmp_path / "zero.json", claim)
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        arms = scenario.arms_by_id(report)
        for arm_id in ("self_inclusive", "leave_one_out"):
            assert Fraction(arms[arm_id]["gradient_variance"]) == 0
            assert arms[arm_id]["squared_signal_to_noise"] is None
            assert arms[arm_id]["is_zero_signal"] is True
        assert Fraction(arms["scale_compensated"]["expected_gradient"]) == Fraction(-11, 8)
        recommendation = report["estimator_study"]["recommendation"]
        # Only the (degenerate) scale-compensated arm carries a nonzero expectation;
        # the auditor must not dress a deterministic constant up as a variance win.
        assert recommendation["preferred_arm"] is None
        assert recommendation["verdict"] == "insufficient_signal"
        assert "零方差" in recommendation["rationale"]

    def test_cli_stochastic_latent_environment_repeats_outcomes_explicitly(self):
        tmp_path = self._tmp_path()
        claim = scenario.base_claim("t4-stochastic")
        claim["environment"] = {
            "kind": "stochastic_latent_correctness",
            "latent_correctness_symbol": "C | F_solve",
            "conditional_laws": {
                "y1": {"kind": "bernoulli", "p_cond": "1/2"},
                "y0": {"kind": "bernoulli", "p_cond": "1/2"},
            },
        }
        claim["estimator_study"] = {
            "group_size": 2,
            "policy_atoms": [
                scenario.atom("y1", "1", "1/2", [("1/2", "1")]),
                scenario.atom("y0", "-1", "1/2", [("1/2", "1")]),
            ],
        }
        claim_path = scenario.write_json(tmp_path / "stoch.json", claim)
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["estimator_study"]
        assert study["deterministic_verifier_calls"] == 0
        assert Fraction(study["target_gradient"]) == 0
        arms = scenario.arms_by_id(report)
        assert arms["leave_one_out"]["enumerated_groups"] == 16
        assert Fraction(arms["leave_one_out"]["gradient_variance"]) == Fraction(1, 16)
        assert Fraction(arms["self_inclusive"]["gradient_variance"]) == Fraction(1, 64)
        assert study["recommendation"]["verdict"] == "insufficient_signal"
        assert study["recommendation"]["preferred_arm"] is None

    def test_cli_rejects_inconsistent_estimator_study_declarations(self):
        tmp_path = self._tmp_path()
        claim = scenario.det_baseline_claim()
        claim["estimator_study"]["group_size"] = 3
        claim_path = scenario.write_json(tmp_path / "bad.json", claim)
        output_path = tmp_path / "should-not-exist.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        # group_size 3 is a legal declaration: the frozen atoms still sum to one.
        assert result.returncode == 0, result.stderr
        assert json.loads(output_path.read_text(encoding="utf-8"))["estimator_study"]

        claim = scenario.det_baseline_claim()
        claim["estimator_study"]["policy_atoms"][0]["weight"] = "1/2"
        claim_path = scenario.write_json(tmp_path / "bad-weights.json", claim)
        bad_output = tmp_path / "bad-weights-report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(bad_output))
        assert result.returncode == 2
        assert "sum to 1" in result.stderr
        assert not bad_output.exists()

        claim = scenario.det_baseline_claim()
        claim["estimator_study"]["weighted_baselines"] = [{"kind": "segment"}]
        claim_path = scenario.write_json(tmp_path / "bad-weighting.json", claim)
        weighting_output = tmp_path / "bad-weighting-report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(weighting_output))
        assert result.returncode == 2
        assert "weights" in result.stderr
        assert not weighting_output.exists()

    def test_independent_exact_recomputation_matches_estimator_study(self):
        tmp_path = self._tmp_path()
        for claim in (scenario.det_baseline_claim(), scenario.rb_claim()):
            claim_path = scenario.write_json(tmp_path / f"{claim['witness_id']}.json", claim)
            output_path = tmp_path / f"{claim['witness_id']}.report.json"
            result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))
            assert result.returncode == 0, result.stderr

            recompute = subprocess.run(
                [sys.executable, str(RECOMPUTE), "--input", str(claim_path), "--report", str(output_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert recompute.returncode == 0, recompute.stdout + recompute.stderr
            recomputed = json.loads(recompute.stdout)
            assert recomputed["status"] == "match", recomputed
            assert recomputed["mismatches"] == []
            assert recomputed["checked_arms"] >= 3
        assert RecomputeDependencyAudit(ROOT).project_dependencies(RECOMPUTE) == ()

    def test_checked_in_estimator_examples_run_and_recompute(self):
        tmp_path = self._tmp_path()
        cases = [
            "t4-det-baseline.json",
            "t4-det-rao-blackwell.json",
            "t4-det-constant-confidence.json",
            "t4-det-zero-variance.json",
            "t4-stochastic-latent.json",
        ]
        for filename in cases:
            input_path = ROOT / "examples" / "audit" / filename
            output_path = tmp_path / f"{filename}.report.json"
            result = scenario.run_cli("--input", str(input_path), "--output", str(output_path))
            assert result.returncode == 0, f"{filename}: {result.stderr}"
            report = json.loads(output_path.read_text(encoding="utf-8"))
            assert report["estimator_study"]["recommendation"]["rationale"]
            recompute = subprocess.run(
                [sys.executable, str(RECOMPUTE), "--input", str(input_path), "--report", str(output_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert recompute.returncode == 0, f"{filename}: {recompute.stdout}"
            assert json.loads(recompute.stdout)["status"] == "match"
