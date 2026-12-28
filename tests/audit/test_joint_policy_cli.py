"""Public CLI seam for T2 joint-policy bridge propositions (spec #127)."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from tests.recompute_dependencies import RecomputeDependencyAudit
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]


class JointPolicyCliScenario:
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def report_path_not_written(self, tmp_path: Path) -> bool:
        return not (tmp_path / "report.json").exists()


scenario = JointPolicyCliScenario()


class TestJointPolicyCli(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_deterministic_verifier_refutes_marginal_to_conditional_optimum(self):
        tmp_path = self._tmp_path()
        """Two prompts share one answer, but exact matching gives opposite outcomes."""
        claim_path = ROOT / "examples" / "audit" / "joint-policy-det-counterexample.json"
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 1, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["status"] == "refuted"
        assert report["classification"] == "定理适用范围的过度外推"
        bridge = {row["id"]: row for row in report["bridges"]}
        assert bridge["T2-BP2-marginal-implies-conditional-optimum"]["status"] == "explicit_counterexample"
        optimum = report["counterexample"]["conditional_optimum"]
        assert optimum["expected_reward"] == "5/4"
        assert optimum["accuracy"] == "1/2"
        marginal = report["counterexample"]["marginal_optimum"]
        assert marginal["expected_reward"] == "9/8"
        assert marginal["optimal_confidence_by_answer"]["shared"] == "1/2"
        assert "Brier properness 未被否定" in report["preserved_criticisms"]["properness"]
        independently = subprocess.run(
            [sys.executable, str(ROOT / "proofs" / "verifiers" / "recompute_joint_policy.py"),
             "--input", str(claim_path), "--report", str(output_path), "--rediscover"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert independently.returncode == 0, independently.stdout + independently.stderr
        deterministic_evidence = json.loads(independently.stdout)
        assert deterministic_evidence["mismatches"] == []
        assert deterministic_evidence["rediscovered_marginal_counterexample"] is True
        assert deterministic_evidence["rediscovered_marginal_witness"]["conditional_reward"] == "5/4"
        assert deterministic_evidence["rediscovered_marginal_witness"]["marginal_reward"] == "9/8"

    def test_deterministic_full_information_joint_optimum_preserves_accuracy(self):
        tmp_path = self._tmp_path()
        """At the pre-answer state both candidates have the same conditional mean."""
        claim = {
            "schema_version": 1,
            "environment_id": "joint-optimum-accuracy-inversion",
            "environment": {
                "kind": "deterministic_verifier",
                "verifier": "exact_match(prompt, answer, standard_answer)",
                "latent_correctness_symbol": "c_det(prompt, answer)",
            },
            "information_states": {
                "pre_answer": "G_prompt = sigma(prompt)",
                "reporting": "F_trajectory = sigma(prompt, answer, analysis)",
            },
            "joint_distribution": [
                {"atom_id": "a", "prompt": "x", "solve_segment": "a", "weight": "1/2", "outcome": 1},
                {"atom_id": "b", "prompt": "x", "solve_segment": "b", "weight": "1/2", "outcome": 0},
            ],
            "policy_space": "deterministic_complete_joint_policies",
            "candidate_answers": ["a", "b"],
            "marginal_information": "prompt",
            "reporting_actions": ["0", "1/2", "1"],
        }
        claim_path = tmp_path / "accuracy.json"
        claim_path.write_text(json.dumps(claim), encoding="utf-8")
        result = scenario.run_cli("--input", str(claim_path), "--output", str(tmp_path / "report.json"))

        assert result.returncode == 1, result.stderr
        report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
        comparison = report["counterexample"]["joint_accuracy_inversion"]
        assert comparison["status"] == "proved_for_declared_finite_space"
        assert comparison["reward_optimal_policy"]["answer"] == "a"
        assert comparison["reward_optimal_policy"]["expected_reward"] == "3/2"
        assert comparison["accuracy_optimal_policy"]["answer"] == "a"
        assert comparison["accuracy_optimal_policy"]["accuracy"] == "1"
        bridges = {row["id"]: row for row in report["bridges"]}
        assert bridges["T2-BP3-joint-optimum-preserves-accuracy-order"]["status"] == "proved"

    def test_stochastic_latent_joint_optimum_strictly_reverses_accuracy(self):
        tmp_path = self._tmp_path()
        claim = json.loads((ROOT / "examples" / "audit" / "joint-policy-stochastic-inversion.json").read_text(encoding="utf-8"))
        claim_path = tmp_path / "stochastic.json"
        claim_path.write_text(json.dumps(claim), encoding="utf-8")
        output = tmp_path / "report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(output))

        assert result.returncode == 1, result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        comparison = report["counterexample"]["joint_accuracy_inversion"]
        assert comparison["status"] == "explicit_counterexample"
        assert comparison["reward_optimal_policy"]["answer"] == "a"
        assert comparison["reward_optimal_policy"]["expected_reward"] == "6/5"
        assert comparison["reward_optimal_policy"]["accuracy"] == "2/5"
        assert comparison["accuracy_optimal_policy"]["answer"] == "b"
        assert comparison["accuracy_optimal_policy"]["expected_reward"] == "9/8"
        assert comparison["accuracy_optimal_policy"]["accuracy"] == "1/2"
        assert comparison["pre_answer_conditional_rates"] == {"a": "2/5", "b": "1/2"}
        assert comparison["reward_optimal_policy"]["confidence_by_information_state"] == {"a0": "0", "a1": "1"}
        assert comparison["accuracy_optimal_policy"]["confidence_by_information_state"] == {"b0": "1/2"}

    def test_incompatible_environment_declaration_fails_without_inventing_probability(self):
        tmp_path = self._tmp_path()
        claim = json.loads((ROOT / "examples" / "audit" / "joint-policy-stochastic-inversion.json").read_text(encoding="utf-8"))
        claim["environment"]["kind"] = "deterministic_verifier"
        claim_path = tmp_path / "invalid.json"
        claim_path.write_text(json.dumps(claim), encoding="utf-8")
        output = tmp_path / "report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(output))

        assert result.returncode == 2
        assert not output.exists()
        assert "deterministic" in result.stderr

    def test_stochastic_properness_positive_control_uses_one_reporting_state(self):
        tmp_path = self._tmp_path()
        claim = {
            "schema_version": 1,
            "environment_id": "bernoulli-positive-control",
            "environment": {
                "kind": "stochastic_latent_correctness",
                "latent_correctness_symbol": "C | F_one ~ Bernoulli(1/3)",
            },
            "information_states": {"pre_answer": "G", "reporting": "F_one"},
            "joint_distribution": [
                {"atom_id": "wrong", "prompt": "x", "solve_segment": "a", "analysis": "one", "weight": "2/3", "conditional_rate": "1/3", "outcome": 0},
                {"atom_id": "correct", "prompt": "x", "solve_segment": "a", "analysis": "one", "weight": "1/3", "conditional_rate": "1/3", "outcome": 1},
            ],
            "policy_space": "fixed_answer_distribution",
            "marginal_information": "answer",
            "reporting_actions": ["0", "1/3", "1/2", "1"],
        }
        source = tmp_path / "positive.json"
        source.write_text(json.dumps(claim), encoding="utf-8")
        output = tmp_path / "report.json"
        result = scenario.run_cli("--input", str(source), "--output", str(output))

        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["status"] == "ok"
        assert report["counterexample"]["conditional_optimum"]["expected_brier_risk"] == "2/9"
        assert report["counterexample"]["marginal_optimum"]["expected_brier_risk"] == "2/9"
        assert report["counterexample"]["conditional_optimum"]["expected_reward"] == "19/18"
        bridges = {row["id"]: row for row in report["bridges"]}
        assert bridges["T2-BP3-joint-optimum-preserves-accuracy-order"]["status"] == "unresolved"
        assert report["claim_taxonomy"]["static_optimum_implies_joint_conditional_calibration"] == "unresolved"

    def test_independent_rational_program_rediscovers_and_matches_inversion(self):
        tmp_path = self._tmp_path()
        source = ROOT / "examples" / "audit" / "joint-policy-stochastic-inversion.json"
        output = tmp_path / "report.json"
        assert scenario.run_cli("--input", str(source), "--output", str(output)).returncode == 1

        recompute = subprocess.run(
            [
                sys.executable,
                str(ROOT / "proofs" / "verifiers" / "recompute_joint_policy.py"),
                "--input", str(source),
                "--report", str(output),
                "--rediscover",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        assert recompute.returncode == 0, recompute.stderr + recompute.stdout
        evidence = json.loads(recompute.stdout)
        assert evidence["status"] == "match"
        assert evidence["rediscovered_inversion"] is True
        assert Fraction(evidence["rediscovered_witness"]["A_accuracy"]) < Fraction(evidence["rediscovered_witness"]["B_accuracy"])
        assert Fraction(evidence["rediscovered_witness"]["A_reward"]) > Fraction(evidence["rediscovered_witness"]["B_reward"])
        assert evidence["independently_computed"]["reward_optimal_expected_reward"] == "6/5"
        assert evidence["independently_computed"]["accuracy_optimal_expected_reward"] == "9/8"
        assert evidence["independently_computed"]["reward_optimal_accuracy"] == "2/5"
        assert evidence["independently_computed"]["accuracy_optimal_accuracy"] == "1/2"
        assert RecomputeDependencyAudit(ROOT).project_dependencies(
            ROOT / "proofs" / "verifiers" / "recompute_joint_policy.py"
        ) == ()

    def test_checked_in_stochastic_witness_has_minimal_full_distribution(self):
        tmp_path = self._tmp_path()
        source = ROOT / "examples" / "audit" / "joint-policy-stochastic-inversion.json"
        output = tmp_path / "report.json"
        assert scenario.run_cli("--input", str(source), "--output", str(output)).returncode == 1
        report = json.loads(output.read_text(encoding="utf-8"))
        atoms = report["counterexample"]["full_distribution"]
        assert len(atoms) == 6
        assert {row["information_state"] for row in atoms} == {"a0", "a1", "b0"}
        assert all(row["outcome"] in {"0", "1"} for row in atoms)
        assert all(row["optimal_eq8_reward"] is not None for row in atoms)
        assert report["counterexample"]["minimality"]["positive_reporting_states"] == 3

    def test_unqualified_cross_layer_probability_declaration_fails(self):
        tmp_path = self._tmp_path()
        claim = json.loads((ROOT / "examples" / "audit" / "joint-policy-det-counterexample.json").read_text(encoding="utf-8"))
        claim["environment"]["p"] = "1/2"
        source = tmp_path / "bad.json"
        source.write_text(json.dumps(claim), encoding="utf-8")
        result = scenario.run_cli("--input", str(source), "--output", str(tmp_path / "report.json"))
        assert result.returncode == 2
        assert "unqualified" in result.stderr
        assert scenario.report_path_not_written(tmp_path)

    def test_joint_policy_rejects_json_float_weight_and_confidence(self):
        tmp_path = self._tmp_path()
        base = json.loads(
            (ROOT / "examples" / "audit" / "joint-policy-det-counterexample.json").read_text(
                encoding="utf-8"
            )
        )
        for field, mutator in (
            ("weight", lambda payload: payload["joint_distribution"][0].__setitem__("weight", 0.5)),
            (
                "confidence",
                lambda payload: payload["joint_distribution"][0].__setitem__("confidence", 0.25),
            ),
        ):
            payload = json.loads(json.dumps(base))
            mutator(payload)
            source = tmp_path / f"float-{field}.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            output = tmp_path / f"{field}-report.json"
            result = scenario.run_cli("--input", str(source), "--output", str(output))
            assert result.returncode == 2, field
            assert "float" in result.stderr, field
            assert not output.exists(), field
