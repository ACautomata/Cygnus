"""Independent Lean4 proof seam for the T1 information-state identities."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"


def test_frontier_t1_module_builds_without_unsound_shortcuts() -> None:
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

    build = subprocess.run(
        ["lake", "build"],
        cwd=PROOFS,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr


def test_frontier_t1_public_theorems_have_only_standard_axioms(tmp_path: Path) -> None:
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
