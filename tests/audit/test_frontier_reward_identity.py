"""A Python coefficient mutation must fail even with the real Lean proof."""

import json

import pytest

from tests.test_validate import FacadeHarness, ROOT

pytestmark = pytest.mark.proof


def test_reward_gate_distinguishes_implementation_drift(frontier_build, wrong_weight_repo):
    frontier_build.require_success()
    root = wrong_weight_repo
    (root / "proofs").symlink_to(ROOT / "proofs", target_is_directory=True)
    result, payload = FacadeHarness().run_json(
        root, "--scope", "proof", "--check", "reward-identity"
    )
    assert result.returncode == 1, payload
    report = json.loads((root / "reports/reward-identity.json").read_text())
    assert report["summary"]["proofs"] == ["PASSED", "PASSED"], payload
    assert {gap["reason"] for gap in report["summary"]["gaps"]} == {"test_failed"}
    assert [key for key, row in report["tests"].items() if row["status"] != "passed"] == [
        "tests/reward/test_reward_identity.py::test_valid_reward_identity"
    ]
