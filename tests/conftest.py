"""Shared pytest fixtures for the repository test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.tools.prepare_proofs import ProofPreparer  # noqa: E402


@pytest.fixture(scope="session")
def frontier_build():
    """Session-scoped Frontier build preparation boundary for proof audits.

    The first proof test in a session prepares dependencies and builds Frontier
    once; every later proof test reuses that result.  A failed preparation
    raises when a test calls ``require_success()``, so proof audits never pass
    on an unbuilt or failed build.
    """
    return ProofPreparer(ROOT / "proofs").prepare()
