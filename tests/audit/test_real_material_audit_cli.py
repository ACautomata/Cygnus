"""End-to-end CLI tests for the T6 real-material evidence gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMAND = ROOT / "scripts" / "audit_information_state.py"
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


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(COMMAND), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_unified_command_reports_insufficient_evidence_without_real_trajectory_input(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "real-material-report.json"

    result = run_cli("--input", str(DECLARATION), "--output", str(output_path))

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


def test_real_material_report_is_reproducible_and_does_not_touch_other_inputs(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first_result = run_cli("--input", str(DECLARATION), "--output", str(first))
    second_result = run_cli("--input", str(DECLARATION), "--output", str(second))

    assert first_result.returncode == 0
    assert second_result.returncode == 0
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
    assert first_result.stdout == second_result.stdout
