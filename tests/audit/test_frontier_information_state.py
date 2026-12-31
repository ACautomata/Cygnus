"""Independent Lean4 proof seam for the T1 information-state identities."""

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


class TestFrontierInformationState(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_frontier_t1_module_builds_without_unsound_shortcuts(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        for relative in (
            "Frontier/Audit/InformationState.lean",
            "Frontier/Grid/InformationStateGrid.lean",
        ):
            source = (PROOFS / relative).read_text(encoding="utf-8")
            forbidden = re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source)
            assert forbidden == []

        umbrella = (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
        assert "import Frontier.Audit.InformationState" in umbrella
        assert "import Frontier.Grid.InformationStateGrid" in umbrella

        frontier_build.require_success()

    def test_frontier_t1_public_theorems_have_only_standard_axioms(self) -> None:
        tmp_path = self._make_tmp_path()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "t1_axioms.lean"
        probe.write_text(
            "\n".join(
                [
                    "import Frontier.Audit.InformationState",
                    "import Frontier.Grid.InformationStateGrid",
                    "#print axioms Frontier.audit_cond_brier_risk_decomp",
                    "#print axioms Frontier.audit_det_verifier_cond_brier_zero",
                    "#print axioms Frontier.audit_paper_reward_cond_decomp",
                    "#print axioms Frontier.audit_marginal_not_conditional_counterexample",
                    "#print axioms Frontier.Grid.grid_t1_det_verifier_witness",
                    "#print axioms Frontier.Grid.grid_t1_stochastic_properness_witness",
                    "#print axioms Frontier.Grid.grid_t1_marginal_not_conditional_witness",
                ]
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
        assert "depends on axioms" in checked.stdout
