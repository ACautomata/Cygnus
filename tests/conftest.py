"""Shared pytest fixtures for the repository test suite."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.tools.prepare_proofs import ProofPreparer  # noqa: E402
from tests.test_validate import FacadeHarness  # noqa: E402


@pytest.fixture(scope="session")
def frontier_build():
    """Session-scoped Frontier build preparation boundary for proof audits.

    The first proof test in a session prepares dependencies and builds Frontier
    once; every later proof test reuses that result.  A failed preparation
    raises when a test calls ``require_success()``, so proof audits never pass
    on an unbuilt or failed build.
    """
    return ProofPreparer(ROOT / "proofs").prepare()


@pytest.fixture
def reward_repo(tmp_path):
    root = FacadeHarness().make_root(tmp_path)
    for relative in (
        "cygnus/__init__.py",
        "cygnus/cli/__init__.py",
        "cygnus/cli/reward_identity.py",
        "cygnus/reward/__init__.py",
        "cygnus/reward/formula.py",
        "cygnus/reward/model.py",
        "cygnus/reward/shape.py",
        "tests/reward/test_reward_identity.py",
    ):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    FacadeHarness().init_git_repo(root)
    return root


@pytest.fixture
def wrong_weight_repo(reward_repo):
    source = reward_repo / "cygnus/reward/shape.py"
    original = source.read_text()
    mutant = original.replace("self.brier_coefficient,", "0.25,", 1)
    assert mutant != original
    source.write_text(mutant)
    return reward_repo
