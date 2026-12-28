"""Shared pytest path bootstrap and proof build session holder."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.tools.prepare_proofs import BuildResult, ProofPreparer  # noqa: E402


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
