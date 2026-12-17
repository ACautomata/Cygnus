"""Independent Lean4 proof seam for the T1 information-state identities."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"

pytestmark = pytest.mark.proof


def test_frontier_t1_module_builds_without_unsound_shortcuts(frontier_build) -> None:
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


def test_frontier_t1_public_theorems_have_only_standard_axioms(
    tmp_path: Path, frontier_build
) -> None:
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
