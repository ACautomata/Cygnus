"""A Python coefficient mutation must fail even with the real Lean proof."""

import json
import shutil

import pytest

from tests.test_validate import FacadeHarness, ROOT

pytestmark = pytest.mark.proof


def test_reward_gate_distinguishes_implementation_drift(frontier_build, tmp_path):
    frontier_build.require_success()
    root = FacadeHarness.make_root(tmp_path)
    (root / "proofs").symlink_to(ROOT / "proofs", target_is_directory=True)
    for relative in (
        "cygnus/__init__.py",
        "cygnus/reward/__init__.py",
        "cygnus/reward/formula.py",
        "tests/reward/test_reward_identity.py",
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    source = root / "cygnus/reward/formula.py"
    source.write_text(source.read_text().replace("brier_coefficient * brier", "0.25 * brier"))
    FacadeHarness.init_git_repo(root)
    result, payload = FacadeHarness.run_json(
        root, "--scope", "proof", "--check", "reward-identity"
    )
    assert result.returncode == 1, payload
    report = json.loads((root / "reports/reward-identity.json").read_text())
    assert report["summary"]["proofs"] == ["PASSED", "PASSED"], payload
    assert {gap["reason"] for gap in report["summary"]["gaps"]} == {"test_failed"}
    assert [key for key, row in report["tests"].items() if row["status"] != "passed"] == [
        "tests/reward/test_reward_identity.py::test_valid_reward_identity"
    ]
