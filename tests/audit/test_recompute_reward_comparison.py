"""Independent exact-rational recomputation of the T3 reward comparison."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "scripts/audit_joint_policy.py"
RECOMPUTE = ROOT / "scripts/recompute_joint_policy.py"
STUDY = ROOT / "examples/audit/reward-comparison-study.json"


def _report(tmp_path: Path) -> Path:
    output = tmp_path / "reward-report.json"
    result = subprocess.run(
        [sys.executable, str(AUDIT), "--input", str(STUDY), "--output", str(output), "--reward-comparison"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output


def test_independent_exact_recomputation_matches_every_brier_candidate(tmp_path):
    report = _report(tmp_path)
    result = subprocess.run(
        [sys.executable, str(RECOMPUTE), "--input", str(STUDY), "--report", str(report), "--reward-comparison"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "match"
    assert payload["mismatches"] == []
    assert payload["reward_comparison"]["checked_candidates"] == [
        "paper_code", "brier_extra_1/5", "brier_extra_1", "brier_extra_2", "brier_extra_3",
    ]
    assert payload["reward_comparison"]["lean_grid_witness"] == {
        "accuracy_a": "1/4", "accuracy_b": "2/5",
        "paper_policy_a": "17/16", "paper_policy_b": "27/25",
        "weight1_policy_a": "1", "weight1_policy_b": "24/25",
    }
    assert payload["reward_comparison"]["static_low_rate_witness"] == {
        "rate": "1/4", "zero_rate": "1", "value": "15/16",
    }


def test_independent_recomputation_rejects_a_tampered_brier_value(tmp_path):
    report = _report(tmp_path)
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
