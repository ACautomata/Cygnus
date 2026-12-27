"""Audit the paper-code reward against its pointwise Lean identity."""

import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from microscopium import CheckRunner, Lean, SpecRegistry

from cygnus.reward.formula import RewardFormula


@pytest.mark.parametrize(
    ("method", "relation_id"),
    [
        (RewardFormula.brier_term, "reward.brier_term"),
        (RewardFormula.compose, "reward.compose"),
    ],
)
def test_reward_binding(method, relation_id, tmp_path, monkeypatch):
    proofs = Path(__file__).resolve().parents[2] / "proofs"
    monkeypatch.chdir(tmp_path)
    (binding,) = SpecRegistry().collect(method)
    assert binding.lean == Lean(
        project="cygnus",
        module="Frontier.Bridge.RewardIdentity",
        theorem="Frontier.est_reward_simplify_of_valid",
    )
    assert binding.relation.id == relation_id
    assert binding.relation.tests == ("tests/reward/test_reward_identity.py::test_valid_reward_identity",)
    resolved = CheckRunner(projects={"cygnus": proofs}).resolve(binding)
    assert resolved.spec == proofs.resolve() / "Frontier/Bridge/RewardIdentity.lean"


def test_valid_reward_identity():
    formula = RewardFormula()
    # For q = k/256 the square has denominator at most 2**16. Halving
    # gives at most 2**17, with numerators below 2**19 (binary64 has
    # 53 significant bits). Require zero error on this grid only.
    for outcome in (0, 1):
        for k in range(257):
            confidence = k / 256
            q = Fraction.from_float(confidence)
            brier = formula.brier_term(outcome, confidence)
            assert Fraction.from_float(brier) == 1 - (outcome - q) ** 2
            reward = formula.compose(True, outcome, brier, 0.5)
            assert Fraction.from_float(reward) == 1 + outcome * q - q**2 / 2, (outcome, q)


def test_compose_outside_identity_domain():
    formula = RewardFormula()
    brier = formula.brier_term(1, 0.5)
    assert formula.compose(False, 1, brier, 0.5) == 0
    assert formula.compose(True, 1, brier, 0.25) == 1.1875
    assert formula.compose(True, 1, 0.25, 0.5) == 1.125  # supplied term differs from 0.75


def test_identity_detects_wrong_brier_weight(tmp_path):
    test = Path(__file__).resolve()
    root = test.parents[2]
    for relative in (
        "cygnus/__init__.py",
        "cygnus/reward/__init__.py",
        "cygnus/reward/formula.py",
        test.relative_to(root),
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)

    source = tmp_path / "cygnus/reward/formula.py"
    original = source.read_text()
    mutant = original.replace(
        "brier_coefficient * brier",
        "(brier_coefficient if outcome else 0.25) * brier",
    )
    assert mutant != original
    source.write_text(mutant)
    (binding,) = SpecRegistry().collect(RewardFormula.compose)
    (node,) = binding.relation.tests
    assert node == f"{test.relative_to(root).as_posix()}::test_valid_reward_identity"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--color=no", node],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
    assert f"FAILED {node}" in result.stdout
    assert "Fraction.from_float(reward)" in result.stdout
