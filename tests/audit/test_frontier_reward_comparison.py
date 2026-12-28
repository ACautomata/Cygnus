"""Lean public-theorem seam for the T3 reward-shape comparison."""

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
PUBLIC_THEOREMS = (
    "Frontier.audit_brier_extra_weight_static_low_rate_reversal",
    "Frontier.audit_brier_extra_weight_one_low_rate_witness",
    "Frontier.Grid.grid_t3_brier_extra_weight_inversion",
)


class TestFrontierRewardComparison(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_frontier_t3_sources_avoid_unsound_shortcuts(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        for relative in ("Frontier/Audit/RewardComparison.lean", "Frontier/Grid/RewardComparisonGrid.lean"):
            source = (PROOFS / relative).read_text(encoding="utf-8")
            assert re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source) == []
        umbrella = (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
        assert "import Frontier.Audit.RewardComparison" in umbrella
        assert "import Frontier.Grid.RewardComparisonGrid" in umbrella
        frontier_build.require_success()

    def test_frontier_t3_public_theorems_use_only_standard_axioms(self) -> None:
        tmp_path = self._make_tmp_path()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "t3_axioms.lean"
        probe.write_text(
            "import Frontier.Audit.RewardComparison\nimport Frontier.Grid.RewardComparisonGrid\n"
            + "\n".join(f"#print axioms {name}" for name in PUBLIC_THEOREMS)
            + "\n",
            encoding="utf-8",
        )
        checked = subprocess.run(
            ["lake", "env", "lean", str(probe)], cwd=PROOFS, capture_output=True, text=True, check=False
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
        assert "sorryAx" not in checked.stdout
        assert "depends on axioms" in checked.stdout
        for forbidden in ("Lean.ofReduceBool", "Lean.trustCompiler"):
            assert forbidden not in checked.stdout
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for line in checked.stdout.splitlines():
            if "depends on axioms" in line:
                listed = line.split("depends on axioms", 1)[1]
                for name in re.findall(r"[A-Za-z_][A-Za-z0-9_.']*", listed):
                    assert name in allowed, f"unexpected axiom: {name} in {line}"
