"""End-to-end CLI tests for the T6 real-material evidence gate."""


from __future__ import annotations


import hashlib
import json
import subprocess
import sys
from pathlib import Path
import unittest
import tempfile


ROOT = Path(__file__).resolve().parents[2]


DECLARATION = ROOT / "examples" / "audit" / "real-material-spec125.json"


REQUIRED_FIELDS = (
    "question",
    "group",
    "solve_segment",
    "confidence",
    "outcome",
    "reward_components",
    "token",
    "logprob",
    "mask",
)


class RealMaterialAuditCliScenario:
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )


scenario = RealMaterialAuditCliScenario()


class TestRealMaterialAuditCli(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def test_unified_command_reports_insufficient_evidence_without_real_trajectory_input(self):
        tmp_path = self._tmp_path()
        output_path = tmp_path / "real-material-report.json"

        result = scenario.run_cli("--input", str(DECLARATION), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report["status"] == "insufficient_evidence"
        assert report["schema_version"] == 1
        assert report["study_id"] == "spec125-real-material-audit"

        # No unaggregated trajectory input exists: no input hash may be invented.
        assert report["trajectory_inputs"] == []
        assert report["input_sha256"] is None
        assert report["input_hash"]["status"] == "no_input_exists"
        assert report["input_hash"]["value"] is None
        assert len(report["declaration_sha256"]) == 64
        assert report["declaration_sha256"] != report["input_sha256"]

        assert report["software"]["python_version"]
        assert report["software"]["package_version"] == "0.1.0"
        assert report["software"]["lean_toolchain"] == "leanprover/lean4:v4.36.0"
        assert report["software"]["mathlib_rev"]

        assert tuple(report["required_trajectory_fields"]) == REQUIRED_FIELDS
        assert tuple(report["missing_fields"]) == REQUIRED_FIELDS
        for field in REQUIRED_FIELDS:
            entry = report["field_evidence"][field]
            assert entry["present_in_unaggregated_trajectory"] is False
            assert entry["label_zh"]
            assert entry["capability_downgrade"]

        # No synthetic substitute values for the two requested real-material measurements.
        frequency = report["counterexample_frequency"]
        gradient = report["frozen_actor_gradient_recomputation"]
        assert frequency["status"] == "insufficient_evidence"
        assert frequency["value"] is None
        assert tuple(frequency["missing_fields"]) == REQUIRED_FIELDS
        assert gradient["status"] == "insufficient_evidence"
        assert gradient["value"] is None
        assert tuple(gradient["missing_fields"]) == REQUIRED_FIELDS
        assert report["no_substitute_values"] is True
        assert report["semantics"]["audit_kind"] == "real_material_trajectory_audit"

        sources = {item["source_id"]: item for item in report["sources"]}
        assert "github-rlcr-repo" in sources
        repo = sources["github-rlcr-repo"]
        assert repo["revision"] == "be2624b1753d738b9552df4dd6d50ac33b3668ee"
        assert repo["unaggregated_training_rollout"] is False
        assert repo["why_not_rollout"]
        assert "hf-collection-rlcr" in sources

        assert "insufficient_evidence" in result.stdout
        assert "无未聚合真实轨迹输入" in result.stdout
        assert "缺失字段" in result.stdout
        assert "输入哈希" in result.stdout

    def test_real_material_report_is_reproducible_and_does_not_touch_other_inputs(self):
        tmp_path = self._tmp_path()
        first = tmp_path / "first.json"
        second = tmp_path / "second.json"
        first_result = scenario.run_cli("--input", str(DECLARATION), "--output", str(first))
        second_result = scenario.run_cli("--input", str(DECLARATION), "--output", str(second))

        assert first_result.returncode == 0
        assert second_result.returncode == 0
        assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
        assert first_result.stdout == second_result.stdout

    def test_complete_witness_trajectory_measures_frequency_and_gradient_exactly(self):
        tmp_path = self._tmp_path()
        declaration = ROOT / "examples" / "audit" / "real-material-witness-complete.json"
        output = tmp_path / "complete-report.json"

        result = scenario.run_cli("--input", str(declaration), "--output", str(output))

        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["status"] == "measured"
        assert report["missing_fields"] == []
        assert report["record_count"] == 4
        assert report["trajectory_input_kind"] == "witness"
        assert report["trajectory_input_classification"]["is_official_real_data"] is False
        assert report["official_real_data_supplied"] is False
        assert "witness" in report["trajectory_input_classification"]["note"]
        assert "不是论文官方真实 rollout" in result.stdout
        assert report["semantics"]["substitute_values_generated"] is False
        assert report["no_substitute_values"] is True

        input_path = ROOT / "examples" / "audit" / "witness-trajectories-complete.json"
        digest = hashlib.sha256(input_path.read_bytes()).hexdigest()
        assert report["input_hash"]["status"] == "verified"
        assert report["input_sha256"] == digest
        assert report["input_hash"]["value"] == digest
        assert report["trajectory_input_files"][0]["sha256"] == digest
        assert report["trajectory_input_files"][0]["record_count"] == 4

        frequency = report["counterexample_frequency"]
        assert frequency["status"] == "measured"
        assert frequency["value"] == "1/2"
        assert frequency["missing_fields"] == []
        assert frequency["summary"]["inverted_group_count"] == "1"
        assert frequency["summary"]["eligible_group_count"] == "2"
        groups = {row["group_id"]: row for row in frequency["per_group"]}
        assert groups["g1"]["strict_accuracy_inversion"] is True
        assert groups["g1"]["reward_optimal_segment"] == "reward_high_wrong"
        assert groups["g1"]["accuracy_optimal_segment"] == "accuracy_high_right"
        assert groups["g2"]["strict_accuracy_inversion"] is False

        gradient = report["frozen_actor_gradient_recomputation"]
        assert gradient["status"] == "measured"
        assert gradient["value"] == "3/32"
        assert gradient["missing_fields"] == []
        assert gradient["token_contributions"] == {"a": "0", "b": "3/32"}
        assert gradient["summary"]["rollout_count"] == "4"
        assert gradient["summary"]["masked_token_count"] == "5"
        assert "frozen_behavior_score_surrogate_without_model_jacobian" == (
            gradient["summary"]["gradient_scope"]
        )
        assert "measured (value=1/2)" in result.stdout
        assert "measured (value=3/32)" in result.stdout

    def test_degraded_witness_degrades_gradient_field_by_field_without_fabrication(self):
        tmp_path = self._tmp_path()
        declaration = ROOT / "examples" / "audit" / "real-material-witness-degraded.json"
        output = tmp_path / "degraded-report.json"

        result = scenario.run_cli("--input", str(declaration), "--output", str(output))

        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["status"] == "partially_measured"
        assert report["missing_fields"] == ["logprob", "mask"]
        for field in ("question", "group", "solve_segment", "confidence", "outcome", "reward_components", "token"):
            assert report["field_evidence"][field]["present_in_unaggregated_trajectory"] is True
        assert report["field_evidence"]["logprob"]["present_in_unaggregated_trajectory"] is False
        assert report["field_evidence"]["mask"]["present_in_unaggregated_trajectory"] is False

        frequency = report["counterexample_frequency"]
        assert frequency["status"] == "measured"
        assert frequency["value"] == "1/2"
        assert frequency["missing_fields"] == []

        gradient = report["frozen_actor_gradient_recomputation"]
        assert gradient["status"] == "insufficient_evidence"
        assert gradient["value"] is None
        assert gradient["missing_fields"] == ["logprob", "mask"]
        assert gradient["token_contributions"] == {}
        assert "不生成替代数值" in gradient["reason"]
        assert "null" not in result.stdout or "insufficient_evidence (value=None)" in result.stdout
        assert "insufficient_evidence (value=None)" in result.stdout

    def test_witness_missing_confidence_degrades_frequency_while_gradient_stays_measurable(self):
        tmp_path = self._tmp_path()
        declaration = ROOT / "examples" / "audit" / "real-material-witness-no-confidence.json"
        output = tmp_path / "no-confidence-report.json"

        result = scenario.run_cli("--input", str(declaration), "--output", str(output))

        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["status"] == "partially_measured"
        assert report["missing_fields"] == ["confidence"]
        frequency = report["counterexample_frequency"]
        assert frequency["status"] == "insufficient_evidence"
        assert frequency["value"] is None
        assert frequency["missing_fields"] == ["confidence"]
        gradient = report["frozen_actor_gradient_recomputation"]
        assert gradient["status"] == "measured"
        assert gradient["value"] == "3/32"

    def test_trajectory_input_rejects_json_float_as_invalid_declaration(self):
        tmp_path = self._tmp_path()
        trajectory_path = tmp_path / "float-trajectory.json"
        trajectory_path.write_text(
            json.dumps(
                {
                    "records": [
                        {
                            "question": "q1",
                            "group": "g1",
                            "solve_segment": "s1",
                            "confidence": 0.5,
                            "outcome": 1,
                            "reward_components": {"total": "1"},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        declaration_path = tmp_path / "declaration.json"
        declaration_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "declaration_kind": "real_material_audit",
                    "study_id": "float-rejection",
                    "trajectory_input_kind": "witness",
                    "trajectory_inputs": [str(trajectory_path)],
                    "sources": [
                        {
                            "source_id": "fixture",
                            "kind": "repository_fixture",
                            "locator": str(trajectory_path),
                            "observed_artifacts": [],
                            "available_fields": [],
                            "unaggregated_training_rollout": False,
                            "why_not_rollout": "fixture",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        output = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(declaration_path), "--output", str(output))

        assert result.returncode == 2
        assert "float" in result.stderr
        assert not output.exists()
