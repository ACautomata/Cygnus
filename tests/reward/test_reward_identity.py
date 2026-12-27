"""Audit the paper-code reward against its pointwise Lean identity."""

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
    assert binding.relation.tests
    resolved = CheckRunner(projects={"cygnus": proofs}).resolve(binding)
    assert resolved.spec == proofs / "Frontier/Bridge/RewardIdentity.lean"


def test_valid_reward_identity():
    formula = RewardFormula()
    brier = formula.brier_term(outcome=1, confidence=0.5)
    assert brier == 0.75
    assert formula.compose(True, 1, brier, 0.5) == 1.375
