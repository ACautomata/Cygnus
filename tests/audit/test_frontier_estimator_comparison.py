"""Independent Lean4 proof seam for the T4 estimator-comparison identities."""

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


class TestFrontierEstimatorComparison(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_frontier_t4_module_builds_without_unsound_shortcuts(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        for relative in (
            "Frontier/Audit/EstimatorComparison.lean",
            "Frontier/Grid/EstimatorComparisonGrid.lean",
        ):
            source = (PROOFS / relative).read_text(encoding="utf-8")
            forbidden = re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source)
            assert forbidden == []

        umbrella = (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
        assert "import Frontier.Audit.EstimatorComparison" in umbrella
        assert "import Frontier.Grid.EstimatorComparisonGrid" in umbrella

        frontier_build.require_success()

    def test_frontier_t4_public_theorems_have_only_standard_axioms(self) -> None:
        tmp_path = self._make_tmp_path()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "t4_axioms.lean"
        probe.write_text(
            "\n".join(
                [
                    "import Frontier.Audit.EstimatorComparison",
                    "import Frontier.Grid.EstimatorComparisonGrid",
                    "#print axioms Frontier.audit_self_inclusive_scaling",
                    "#print axioms Frontier.audit_loo_unbiased",
                    "#print axioms Frontier.audit_scale_compensated_bias",
                    "#print axioms Frontier.audit_weighted_baseline_unbiased_iff",
                    "#print axioms Frontier.audit_weighted_baseline_unbiased_of_cross_zero",
                    "#print axioms Frontier.audit_rao_blackwell_variance_drop",
                    "#print axioms Frontier.audit_rao_blackwell_variance_nonincreasing",
                    "#print axioms Frontier.audit_zero_variance_group_no_signal",
                    "#print axioms Frontier.Grid.grid_t4_baseline_moments",
                    "#print axioms Frontier.Grid.grid_t4_scale_compensated_zero_signal",
                    "#print axioms Frontier.Grid.grid_t4_snr_identity",
                    "#print axioms Frontier.Grid.grid_t4_snr_identity_rat",
                    "#print axioms Frontier.Grid.grid_t4_rao_blackwell_share",
                    "#print axioms Frontier.Grid.grid_t4_rao_blackwell_share_rat",
                    "#print axioms Frontier.Grid.grid_t4_weighted_baseline_condition",
                    "#print axioms Frontier.Grid.grid_t4_weighted_baseline_condition_rat",
                    "#print axioms Frontier.Grid.grid_t4_zero_variance_group",
                    "#print axioms Frontier.Grid.grid_t4_scale_compensated_zero_signal_rat",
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
        lines = [
            line for line in checked.stdout.splitlines()
            if "depends on axioms" in line or "does not depend on any axioms" in line
        ]
        assert len(lines) == 18, checked.stdout
        for line in lines:
            if "does not depend on any axioms" not in line:
                assert "Classical.choice" in line or "propext" in line
