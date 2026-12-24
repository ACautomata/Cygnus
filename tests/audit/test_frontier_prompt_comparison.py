"""Independent Lean proof seam for prompt-comparison reporting rules."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROOFS = ROOT / "proofs"
MODULE = "Frontier/Audit/PromptComparison.lean"
PUBLIC_THEOREMS = [
    "Frontier.prompt_pair_shared_outcome",
    "Frontier.prompt_parse_partition",
    "Frontier.prompt_quantile_index_lt",
    "Frontier.prompt_no_regression_does_not_trigger",
    "Frontier.prompt_parse_regression_triggers",
    "Frontier.prompt_brier_regression_triggers",
    "Frontier.prompt_auroc_regression_triggers",
]

pytestmark = pytest.mark.proof


def test_prompt_comparison_module_builds_and_maps_to_production(frontier_build) -> None:
    source = (PROOFS / MODULE).read_text(encoding="utf-8")
    assert re.findall(r"\b(sorry|admit|native_decide|axiom)\b", source) == []
    assert "cygnus/evaluation/prompt_comparison.py" in source
    assert "cygnus/reward/prompt_comparison.py" in source
    assert "does not identify it with semantic grounding" in source
    assert "import Frontier.Audit.PromptComparison" in (
        PROOFS / "Frontier.lean"
    ).read_text(encoding="utf-8")
    frontier_build.require_success()


def test_prompt_comparison_public_theorems_have_only_standard_axioms(
    tmp_path: Path, frontier_build
) -> None:
    frontier_build.require_success()
    probe = tmp_path / "prompt_comparison_axioms.lean"
    probe.write_text(
        "\n".join(
            ["import Frontier.Audit.PromptComparison"]
            + [f"#print axioms {name}" for name in PUBLIC_THEOREMS]
        ) + "\n",
        encoding="utf-8",
    )
    checked = subprocess.run(
        ["lake", "env", "lean", str(probe)], cwd=PROOFS,
        capture_output=True, text=True, check=False,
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
            dependencies = line.split("[", 1)[1].split("]", 1)[0]
            assert set(dependencies.split(", ")) <= {
                "propext", "Classical.choice", "Quot.sound"
            }
