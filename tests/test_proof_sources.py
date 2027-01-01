"""Frontier Lean sources avoid unsound shortcuts.

The gradient-policy formalization standard forbids ``sorry``, ``admit``,
``native_decide`` and new ``axiom`` declarations in Frontier proofs. This
textual scan enforces that rule for every Frontier source file; axiom closures
are audited by the ``reward-identity`` Microscopium CheckRunner.
"""

from __future__ import annotations

import re
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROOFS = ROOT / "proofs"
FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide|axiom)\b")


class FrontierSources:
    """Locate every Lean source compiled into the Frontier package."""

    def files(self) -> list[Path]:
        frontier = PROOFS / "Frontier"
        return sorted([*frontier.rglob("*.lean"), PROOFS / "Frontier.lean"])


class TestProofSources(unittest.TestCase):
    def test_frontier_sources_avoid_unsound_shortcuts(self):
        violations = []
        for path in FrontierSources().files():
            source = path.read_text(encoding="utf-8")
            found = FORBIDDEN.findall(source)
            if found:
                violations.append(f"{path.relative_to(ROOT)}: {sorted(set(found))}")
        assert violations == []
