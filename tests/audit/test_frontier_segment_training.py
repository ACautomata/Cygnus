"""Independent Lean4 proof seam for rubric-rlcr-st segment algebra."""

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
MODULE = "Frontier/Audit/SegmentTraining.lean"
PUBLIC_THEOREMS = [
    "Frontier.segment_centered_sum",
    "Frontier.segment_advantage_sum_zero",
    "Frontier.segment_zero_mask_no_token_contribution",
    "Frontier.segment_zero_mask_retains_reward",
    "Frontier.segment_joint_main_arm",
    "Frontier.segment_invalid_group_zero_loss",
    "Frontier.segment_microbatch_numerator_concat",
    "Frontier.segment_microbatch_token_mean_invariant",
    "Frontier.segment_gradient_dp_square_scale",
    "Frontier.segment_disjoint_gradient_square_sum",
    "Frontier.segment_joint_worked_example",
    "Frontier.segment_mixed_group_counterexample",
]

pytestmark = pytest.mark.proof


class TestFrontierSegmentTraining(unittest.TestCase):
    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_frontier_st_module_builds_and_maps_to_production(self) -> None:
        frontier_build = FRONTIER_BUILD_SESSION.get()
        source = (PROOFS / MODULE).read_text(encoding="utf-8")

        assert re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source) == []
        assert "cygnus/reward/segment_training.py" in source
        assert "cygnus/adapters/segment_actor.py" in source
        assert "does not assert PPO unbiasedness" in source
        umbrella = (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
        assert "import Frontier.Audit.SegmentTraining" in umbrella

        frontier_build.require_success()

    def test_frontier_st_public_theorems_have_only_standard_axioms(self) -> None:
        tmp_path = self._make_tmp_path()
        frontier_build = FRONTIER_BUILD_SESSION.get()
        frontier_build.require_success()
        probe = tmp_path / "st_axioms.lean"
        probe.write_text(
            "\n".join(
                ["import Frontier.Audit.SegmentTraining"]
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
            line
            for line in checked.stdout.splitlines()
            if "depends on axioms" in line or "does not depend on any axioms" in line
        ]
        assert len(lines) == len(PUBLIC_THEOREMS), checked.stdout
        for line in lines:
            if "does not depend on any axioms" not in line:
                dependencies = line.split("[", 1)[1].split("]", 1)[0]
                assert set(dependencies.split(", ")) <= {
                    "propext", "Classical.choice", "Quot.sound"
                }
