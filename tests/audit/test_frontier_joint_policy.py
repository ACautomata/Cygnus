"""Lean public-theorem seam for the T2 joint-policy bridge."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"
PUBLIC_THEOREMS = (
    "Frontier.audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq",
    "Frontier.audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance",
    "Frontier.audit_deterministic_bayes_value_eq_accuracy",
    "Frontier.audit_deterministic_joint_optimum_preserves_accuracy",
    "Frontier.Grid.grid_t2_stochastic_accuracy_inversion",
    "Frontier.Grid.grid_t2_deterministic_marginal_counterexample",
)


def test_frontier_t2_builds_without_unsound_shortcuts() -> None:
    for relative in ("Frontier/Audit/JointPolicy.lean", "Frontier/Grid/JointPolicyGrid.lean"):
        source = (PROOFS / relative).read_text(encoding="utf-8")
        assert re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source) == []
    assert "import Frontier.Audit.JointPolicy" in (PROOFS / "Frontier.lean").read_text(encoding="utf-8")
    build = subprocess.run(["lake", "build"], cwd=PROOFS, capture_output=True, text=True, check=False)
    assert build.returncode == 0, build.stdout + build.stderr


def test_frontier_t2_public_theorems_have_no_extra_axioms(tmp_path: Path) -> None:
    probe = tmp_path / "t2_axioms.lean"
    probe.write_text(
        "import Frontier.Audit.JointPolicy\nimport Frontier.Grid.JointPolicyGrid\n"
        + "\n".join(f"#print axioms {name}" for name in PUBLIC_THEOREMS)
        + "\n",
        encoding="utf-8",
    )
    checked = subprocess.run(["lake", "env", "lean", str(probe)], cwd=PROOFS, capture_output=True, text=True, check=False)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "sorryAx" not in checked.stdout
    assert "depends on axioms" in checked.stdout
