"""A Python coefficient mutation must fail even with the real Lean proof."""

from __future__ import annotations
import tempfile
import unittest
import json
from pathlib import Path
import pytest
from tests.conftest import FRONTIER_BUILD_SESSION
from tests.test_validate import FacadeHarness, ROOT
pytestmark = pytest.mark.proof

class TestFrontierRewardIdentity(unittest.TestCase):

    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def _make_wrong_weight_repo(self) -> Path:
        root = FacadeHarness().make_reward_repo(self._tmp_path())
        source = root / 'cygnus/reward/shape.py'
        original = source.read_text()
        mutant = original.replace('self.brier_coefficient,', '0.25,', 1)
        assert mutant != original
        source.write_text(mutant)
        return root

    def test_reward_gate_distinguishes_implementation_drift(self):
        frontier_build = FRONTIER_BUILD_SESSION.get()
        wrong_weight_repo = self._make_wrong_weight_repo()
        frontier_build.require_success()
        root = wrong_weight_repo
        for name in (".lake", "lean-toolchain", "lake-manifest.json", "Frontier/Layers"):
            (root / "proofs" / name).symlink_to(ROOT / "proofs" / name)
        result, payload = FacadeHarness().run_json(root, '--scope', 'proof', '--check', 'reward-identity')
        assert result.returncode == 1, payload
        report = json.loads((root / 'reports/reward-identity.json').read_text())
        assert report["inventory"]["passed"], report["inventory"]
        assert report['summary']['proofs'] == ['PASSED', 'PASSED'], payload
        assert {gap['reason'] for gap in report['summary']['gaps']} == {'test_failed'}
        assert [key for key, row in report['tests'].items() if row['status'] != 'passed'] == ['tests/reward/test_reward_identity.py::TestRewardIdentity::test_valid_reward_identity']
