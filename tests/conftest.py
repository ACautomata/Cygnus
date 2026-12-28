"""Shared pytest path bootstrap and proof build session holder."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.tools.prepare_proofs import BuildResult, ProofPreparer  # noqa: E402
from tests.test_validate import FacadeHarness  # noqa: E402


class FrontierBuildSession:
    """Session-scoped Frontier build preparation boundary for proof audits.

    The first caller in a process prepares dependencies and builds Frontier
    once; every later caller reuses the cached result.  A failed preparation
    raises when a test calls ``require_success()``, so proof audits never pass
    on an unbuilt or failed build.
    """

    def __init__(self) -> None:
        self._result: BuildResult | None = None

    def get(self) -> BuildResult:
        """Return the cached Frontier build result, preparing it once."""
        if self._result is None:
            self._result = ProofPreparer(ROOT / "proofs").prepare()
        return self._result


FRONTIER_BUILD_SESSION = FrontierBuildSession()


class RewardRepoBuilder:
    """Create temporary reward repositories for non-fixture test cases."""

    def build(self, tmp_path: Path) -> Path:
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

    def wrong_weight(self, tmp_path: Path) -> Path:
        root = self.build(tmp_path)
        source = root / "cygnus/reward/shape.py"
        original = source.read_text()
        mutant = original.replace("self.brier_coefficient,", "0.25,", 1)
        assert mutant != original
        source.write_text(mutant)
        return root
