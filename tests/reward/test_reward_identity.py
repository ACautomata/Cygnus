"""Audit cygnus/reward/formula.py through the configured paper reward shape."""

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from microscopium import CheckRunner, Lean, SpecRegistry

from cygnus.reward.formula import RewardFormula
from cygnus.reward.model import RewardConfig
from cygnus.reward.shape import RewardShapeSelector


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
    shape = RewardShapeSelector().select(RewardConfig(), RewardFormula())
    # For q = k/256 the square has denominator at most 2**16. Halving
    # gives at most 2**17, with numerators below 2**19 (binary64 has
    # 53 significant bits). Require zero error on this grid only.
    for outcome in (0, 1):
        for k in range(257):
            confidence = k / 256
            q = Fraction.from_float(confidence)
            composition = shape.compose(True, outcome, confidence)
            brier = composition.brier_term
            assert Fraction.from_float(brier) == 1 - (outcome - q) ** 2
            reward = composition.reward
            assert Fraction.from_float(reward) == 1 + outcome * q - q**2 / 2, (outcome, q)


def test_compose_outside_identity_domain():
    formula = RewardFormula()
    brier = formula.brier_term(1, 0.5)
    assert formula.compose(False, 1, brier, 0.5) == 0
    assert formula.compose(True, 1, brier, 0.25) == 1.1875
    assert formula.compose(True, 1, 0.25, 0.5) == 1.125  # supplied term differs from 0.75


def test_identity_detects_wrong_brier_weight(wrong_weight_repo):
    (binding,) = SpecRegistry().collect(RewardFormula.compose)
    (node,) = binding.relation.tests
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--color=no", node],
        cwd=wrong_weight_repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
    assert f"FAILED {node}" in result.stdout
    assert "Fraction.from_float(reward)" in result.stdout
