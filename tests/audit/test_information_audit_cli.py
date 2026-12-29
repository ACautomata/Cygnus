"""End-to-end CLI tests for the frozen information-state research audit."""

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


class InformationAuditCliScenario:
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

    def det_verifier_claim(self) -> dict[str, object]:
        """Two solve segments with known binary correctness, each scored at its condition rate."""
        return {
            "schema_version": 1,
            "witness_id": "det-verifier-minimal",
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
                    "confidence": {"kind": "deterministic_scoring", "value": "1/1"},
                    "weight": "1/2",
                },
                {
                    "solve_segment": "y0",
                    "confidence": {"kind": "deterministic_scoring", "value": "0/1"},
                    "weight": "1/2",
                },
            ],
            "reward": {"kind": "paper_code", "format_valid": True},
            "claims": [
                {
                    "id": "det_zero_cond_brier",
                    "kind": "conditional_brier_optimal",
                    "information_state": "F_solve",
                    "expected": "0/1",
                }
            ],
        }

    def stochastic_latent_claim(self) -> dict[str, object]:
        """Two solve segments whose latent correctness stays Bernoulli given y."""
        return {
            "schema_version": 1,
            "witness_id": "stochastic-latent-minimal",
            "information_state": {
                "id": "F_solve",
                "sigma_algebra": "sigma(solve_segment)",
                "contains": ["solve_segment"],
                "excludes": ["latent_correctness"],
            },
            "environment": {
                "kind": "stochastic_latent_correctness",
                "latent_correctness_symbol": "C | F_solve",
                "conditional_laws": {
                    "y_half": {"kind": "bernoulli", "p_cond": "1/2"},
                    "y_third": {"kind": "bernoulli", "p_cond": "1/3"},
                },
            },
            "joint_distribution": [
                {
                    "solve_segment": "y_half",
                    "confidence": {"kind": "deterministic_scoring", "value": "1/2"},
                    "weight": "1/2",
                },
                {
                    "solve_segment": "y_third",
                    "confidence": {"kind": "deterministic_scoring", "value": "1/4"},
                    "weight": "1/2",
                },
            ],
            "reward": {"kind": "paper_code", "format_valid": True},
            "claims": [
                {
                    "id": "properness_control",
                    "kind": "conditional_brier_optimal",
                    "information_state": "F_solve",
                    "expected": "17/72",
                }
            ],
        }


scenario = InformationAuditCliScenario()


RECOMPUTE_COMMAND = ROOT / "proofs" / "verifiers" / "recompute_information_witness.py"


class TestInformationAuditCli(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_cli_runs_deterministic_verifier_witness_with_exact_rationals(self):
        tmp_path = self._tmp_path()
        claim_path = scenario.write_json(tmp_path / "claim.json", scenario.det_verifier_claim())
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["status"] == "ok"
        assert report["witness_id"] == "det-verifier-minimal"
        assert report["input_sha256"]
        assert len(report["input_sha256"]) == 64
        assert report["software"]["python_version"]
        assert report["software"]["package_version"] == "0.1.0"
        assert report["software"]["lean_toolchain"] == "leanprover/lean4:v4.36.0"

        semantics = report["semantics"]
        assert semantics["environment_kind"] == "deterministic_verifier"
        assert semantics["latent_correctness_symbol"] == "c_det(F_solve)"
        assert "P(C=1" not in semantics["conditional_rate_symbol"]
        assert "sigma(solve_segment)" in semantics["information_state"]

        summary = report["summary"]
        assert Fraction(summary["expected_reward"]) == Fraction(5, 4)
        assert Fraction(summary["expected_brier_risk"]) == Fraction(0)
        assert Fraction(summary["marginal_correctness_rate"]) == Fraction(1, 2)

        by_state = summary["by_information_state"]
        assert Fraction(by_state["y1"]["conditional_brier_risk"]) == Fraction(0)
        assert Fraction(by_state["y1"]["expected_reward"]) == Fraction(3, 2)
        assert by_state["y1"]["conditional_correctness"]["kind"] == "deterministic_outcome"
        assert by_state["y1"]["conditional_correctness"]["value"] == "1"
        assert Fraction(by_state["y0"]["conditional_brier_risk"]) == Fraction(0)
        assert Fraction(by_state["y0"]["expected_reward"]) == Fraction(1)
        assert by_state["y0"]["conditional_correctness"]["value"] == "0"

        claims = {item["id"]: item for item in report["claim_results"]}
        assert claims["det_zero_cond_brier"]["status"] == "verified"
        assert "确定性 verifier" in result.stdout

    def test_cli_runs_stochastic_latent_witness_and_preserves_brier_properness(self):
        tmp_path = self._tmp_path()
        claim_path = scenario.write_json(tmp_path / "claim.json", scenario.stochastic_latent_claim())
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 1, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["status"] == "refuted"
        semantics = report["semantics"]
        assert semantics["environment_kind"] == "stochastic_latent_correctness"
        assert semantics["latent_correctness_symbol"] == "C | F_solve ~ Bernoulli(p_cond(F_solve))"
        assert "P(C=1 | F_solve)" in semantics["conditional_rate_symbol"]

        summary = report["summary"]
        # Conditional Brier risk: 1/2 * (1/2 * 1/4 + 1/2 * 1/4) = 1/8,
        # plus 1/2 * (1/3 * (3/4)^2 + 2/3 * (1/4)^2) = 1/2 * 11/48 = 11/96 -> total 23/96.
        assert Fraction(summary["expected_brier_risk"]) == Fraction(23, 96)
        assert Fraction(summary["minimum_expected_brier_risk"]) == Fraction(17, 72)
        # Paper-code reward simplifies to 1 + p*q - q^2/2:
        # At y_half (p=1/2, q=1/2): 1 + 1/4 - 1/8 = 9/8.
        # At y_third (p=1/3, q=1/4): 1 + 1/12 - 1/32 = 101/96.
        assert Fraction(summary["expected_reward"]) == Fraction(9, 8) / 2 + Fraction(101, 96) / 2
        # Optimal conditional expected reward at q=p is 1 + p^2/2: at p=1/3 it is 19/18.
        assert Fraction(summary["optimal_expected_reward"]) == Fraction(9, 8) / 2 + Fraction(19, 18) / 2
        assert Fraction(summary["marginal_correctness_rate"]) == Fraction(5, 12)

        by_state = summary["by_information_state"]
        assert by_state["y_half"]["conditional_correctness"]["kind"] == "bernoulli_latent_correctness"
        assert Fraction(by_state["y_half"]["conditional_brier_risk"]) == Fraction(1, 4)
        assert Fraction(by_state["y_third"]["conditional_brier_risk"]) == Fraction(11, 48)

        claims = {item["id"]: item for item in report["claim_results"]}
        # A genuine properness claim is only optimal where Q = p_cond; the y_third
        # slice under-reports (1/4 vs 1/3), so the global claim is refuted, while
        # the constant-confidence witness below confirms the positive control.
        assert claims["properness_control"]["status"] == "refuted"
        assert "随机潜在正确性" in result.stdout

    def test_cli_accepts_brier_properness_positive_control(self):
        tmp_path = self._tmp_path()
        claim = scenario.stochastic_latent_claim()
        claim["witness_id"] = "brier-properness-positive-control"
        claim["joint_distribution"][1]["confidence"]["value"] = "1/3"
        claim_path = scenario.write_json(tmp_path / "proper.json", claim)
        output_path = tmp_path / "proper-report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert Fraction(report["summary"]["expected_brier_risk"]) == Fraction(17, 72)
        assert Fraction(report["summary"]["expected_reward"]) == Fraction(9, 8) / 2 + Fraction(19, 18) / 2
        assert report["claim_results"][0]["status"] == "verified"

    def test_cli_rejects_false_cross_layer_implication_marginal_to_conditional(self):
        tmp_path = self._tmp_path()
        """Constant confidence q = 1/2 matches the marginal rate 1/2, yet misses both conditional rates."""
        claim = scenario.stochastic_latent_claim()
        claim["witness_id"] = "marginal-not-conditional-negative-control"
        claim["joint_distribution"][0]["confidence"]["value"] = "1/2"
        claim["joint_distribution"][1]["confidence"]["value"] = "1/2"
        claim["claims"] = [
            {
                "id": "marginal_implies_conditional",
                "kind": "marginal_calibration_implies_conditional",
                "information_state": "F_solve",
                "expected": "1/2",
            }
        ]
        claim_path = scenario.write_json(tmp_path / "false-implication.json", claim)
        output_path = tmp_path / "false-implication-report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 1, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["status"] == "refuted"
        assert Fraction(report["summary"]["marginal_correctness_rate"]) == Fraction(5, 12)
        assert Fraction(report["summary"]["expected_confidence"]) == Fraction(1, 2)
        assert report["marginal_calibration_gap"] == "1/12"
        assert Fraction(report["summary"]["expected_brier_risk"]) == Fraction(1, 4)
        assert Fraction(report["summary"]["minimum_expected_brier_risk"]) == Fraction(17, 72)
        assert report["claim_results"][0]["status"] == "refuted"
        assert "y_half" not in report["claim_results"][0]["counterexample"]
        assert report["claim_results"][0]["counterexample"]["y_third"]["conditional_rate"] == "1/3"
        assert "marginal_implies_conditional" in result.stdout
        assert "refuted" in result.stdout

    def test_cli_fails_incompatible_information_state_without_writing_report(self):
        tmp_path = self._tmp_path()
        claim = scenario.det_verifier_claim()
        claim["information_state"]["contains"] = ["solve_segment", "latent_correctness"]
        claim_path = scenario.write_json(tmp_path / "bad-state.json", claim)
        output_path = tmp_path / "should-not-exist.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 2
        assert not output_path.exists()
        assert "information_state" in result.stderr
        error_payload = json.loads(result.stdout)
        assert error_payload["status"] == "error"

    def test_cli_fails_missing_conditional_distribution_without_inventing_p(self):
        tmp_path = self._tmp_path()
        claim = scenario.stochastic_latent_claim()
        del claim["environment"]["conditional_laws"]["y_third"]
        claim_path = scenario.write_json(tmp_path / "missing-law.json", claim)
        output_path = tmp_path / "should-not-exist.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 2
        assert not output_path.exists()
        assert "conditional" in result.stderr
        assert "y_third" in result.stderr

    def test_cli_fails_unqualified_cross_layer_p_replacement(self):
        tmp_path = self._tmp_path()
        claim = scenario.stochastic_latent_claim()
        claim["environment"]["latent_correctness_symbol"] = "p"
        claim["environment"]["p"] = "5/12"
        claim_path = scenario.write_json(tmp_path / "cross-layer-p.json", claim)
        output_path = tmp_path / "should-not-exist.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 2
        assert not output_path.exists()
        assert "unqualified" in result.stderr or "跨层" in result.stderr

    def test_independent_exact_rational_recomputation_matches_audit(self):
        tmp_path = self._tmp_path()
        claim = scenario.stochastic_latent_claim()
        claim["joint_distribution"][1]["confidence"]["value"] = "1/3"
        claim_path = scenario.write_json(tmp_path / "proper.json", claim)
        output_path = tmp_path / "proper-report.json"
        audit_result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))
        assert audit_result.returncode == 0, audit_result.stderr

        recompute = subprocess.run(
            [
                sys.executable,
                str(RECOMPUTE_COMMAND),
                "--input",
                str(claim_path),
                "--report",
                str(output_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        assert recompute.returncode == 0, recompute.stderr
        recomputed = json.loads(recompute.stdout)
        assert recomputed["status"] == "match"
        assert recomputed["input_sha256"] == json.loads(
            output_path.read_text(encoding="utf-8")
        )["input_sha256"]
        assert recomputed["expected_brier_risk"] == "17/72"
        assert recomputed["minimum_expected_brier_risk"] == "17/72"
        assert Fraction(recomputed["expected_reward"]) == Fraction(157, 144)
        assert Fraction(recomputed["optimal_expected_reward"]) == Fraction(157, 144)
        assert RecomputeDependencyAudit(ROOT).project_dependencies(
            ROOT / "proofs" / "verifiers" / "recompute_information_witness.py"
        ) == ()

    def test_checked_in_witnesses_run_and_match_independent_recomputation(self):
        tmp_path = self._tmp_path()
        cases = [
            ("det-verifier-minimal.json", 0, "0", "5/4"),
            ("stochastic-latent-properness.json", 0, "17/72", "157/144"),
            ("marginal-not-conditional-counterexample.json", 1, "1/4", "13/12"),
        ]
        for filename, expected_code, expected_risk, expected_reward in cases:
            input_path = ROOT / "examples" / "audit" / filename
            output_path = tmp_path / f"{filename}.report.json"
            result = scenario.run_cli("--input", str(input_path), "--output", str(output_path))
            assert result.returncode == expected_code, result.stderr

            recompute = subprocess.run(
                [
                    sys.executable,
                    str(RECOMPUTE_COMMAND),
                    "--input",
                    str(input_path),
                    "--report",
                    str(output_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert recompute.returncode == 0, recompute.stderr
            recomputed = json.loads(recompute.stdout)
            assert recomputed["status"] == "match"
            assert recomputed["expected_brier_risk"] == expected_risk
            assert recomputed["expected_reward"] == expected_reward
