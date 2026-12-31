"""Independent Lean4 proof seam for the T5 finite-policy update guarantees."""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import pytest

from tests.conftest import FRONTIER_BUILD_SESSION

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"

pytestmark = pytest.mark.proof
MODULE = "Frontier/Audit/PolicyOptimization.lean"
PUBLIC_THEOREMS = [
    "Frontier.policy_sum_target_eq_zero",
    "Frontier.policy_update_sum_one",
    "Frontier.policy_update_nonnegative",
    "Frontier.policy_update_objective_gain",
    "Frontier.policy_update_gain_of_unclipped",
    "Frontier.policy_update_gain_nonnegative",
    "Frontier.policy_update_gain_strict_of_target_ne_zero",
    "Frontier.policy_target_zero_of_constant_reward",
    "Frontier.policy_update_stationary_of_zero_gradient",
]


class TestFrontierPolicyOptimization(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_frontier_t5_module_builds_without_unsound_shortcuts(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        source = (PROOFS / MODULE).read_text(encoding="utf-8")
        forbidden = re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source)
        assert forbidden == []
        # The module documents the unformalised boundary instead of claiming the
        # concrete Python trajectory is proved.
        assert "recompute_policy_optimization.py" in source

        umbrella = (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
        assert "import Frontier.Audit.PolicyOptimization" in umbrella

        frontier_build.require_success()

    def test_frontier_t5_public_theorems_have_only_standard_axioms(self) -> None:
        tmp_path = self._make_tmp_path()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "t5_axioms.lean"
        probe.write_text(
            "\n".join(
                ["import Frontier.Audit.PolicyOptimization"]
                + [f"#print axioms {name}" for name in PUBLIC_THEOREMS]
            )
            + "\n",
            encoding="utf-8",
        )
        checked = subprocess.run(
            ["lake", "env", "lean", str(probe)],
            cwd=PROOFS,
            capture_output=True,
            text=True,
            check=False,
        )
        assert checked.returncode == 0, checked.stderr
        assert "sorryAx" not in checked.stdout
        lines = [
            line for line in checked.stdout.splitlines()
            if "depends on axioms" in line or "does not depend on any axioms" in line
        ]
        assert len(lines) == len(PUBLIC_THEOREMS), checked.stdout
        for line in lines:
            if "does not depend on any axioms" not in line:
                assert "Classical.choice" in line or "propext" in line
