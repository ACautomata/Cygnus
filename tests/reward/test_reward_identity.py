"""Audit cygnus/reward/formula.py through the configured paper reward shape."""
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
import shutil
import tempfile
import unittest
import pytest
from microscopium import CheckRunner, Lean, SpecRegistry
from cygnus.reward.formula import RewardFormula
from cygnus.reward.model import RewardConfig
from cygnus.reward.shape import RewardShapeSelector

class TestRewardIdentity(unittest.TestCase):

    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def _make_wrong_weight_repo(self) -> Path:
        tmp_root = self._tmp_path()
        root = tmp_root / 'repo'
        (root / 'cygnus' / 'cli').mkdir(parents=True)
        (root / 'cygnus' / 'reward').mkdir(parents=True)
        for relative in ('cygnus/__init__.py', 'cygnus/cli/__init__.py', 'cygnus/cli/reward_identity.py', 'cygnus/reward/__init__.py', 'cygnus/reward/formula.py', 'cygnus/reward/model.py', 'cygnus/reward/shape.py', 'tests/reward/test_reward_identity.py'):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(__file__).resolve().parents[2] / relative, target)
        subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
        subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=root, check=True)
        subprocess.run(['git', 'config', 'user.name', 'Test'], cwd=root, check=True)
        subprocess.run(['git', 'add', '-A'], cwd=root, check=True)
        subprocess.run(['git', 'commit', '-q', '-m', 'base'], cwd=root, check=True)
        source = root / 'cygnus/reward/shape.py'
        original = source.read_text()
        mutant = original.replace('self.brier_coefficient,', '0.25,', 1)
        assert mutant != original
        source.write_text(mutant)
        return root

    def _assert_reward_binding(self, method, relation_id):
        tmp_path = self._tmp_path()
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        proofs = Path(__file__).resolve().parents[2] / 'proofs'
        monkeypatch.chdir(tmp_path)
        binding, = SpecRegistry().collect(method)
        assert binding.lean == Lean(project='cygnus', module='Frontier.Bridge.RewardIdentity', theorem='Frontier.est_reward_simplify_of_valid')
        assert binding.relation.id == relation_id
        assert binding.relation.tests == ('tests/reward/test_reward_identity.py::TestRewardIdentity::test_valid_reward_identity',)
        resolved = CheckRunner(projects={'cygnus': proofs}).resolve(binding)
        assert resolved.spec == proofs.resolve() / 'Frontier/Bridge/RewardIdentity.lean'

    def test_reward_binding_brier_term(self):
        self._assert_reward_binding(RewardFormula.brier_term, 'reward.brier_term')

    def test_reward_binding_compose(self):
        self._assert_reward_binding(RewardFormula.compose, 'reward.compose')

    def test_valid_reward_identity(self):
        shape = RewardShapeSelector().select(RewardConfig(), RewardFormula())
        for outcome in (0, 1):
            for k in range(257):
                confidence = k / 256
                q = Fraction.from_float(confidence)
                composition = shape.compose(True, outcome, confidence)
                brier = composition.brier_term
                assert Fraction.from_float(brier) == 1 - (outcome - q) ** 2
                reward = composition.reward
                assert Fraction.from_float(reward) == 1 + outcome * q - q ** 2 / 2, (outcome, q)

    def test_compose_outside_identity_domain(self):
        formula = RewardFormula()
        brier = formula.brier_term(1, 0.5)
        assert formula.compose(False, 1, brier, 0.5) == 0
        assert formula.compose(True, 1, brier, 0.25) == 1.1875
        assert formula.compose(True, 1, 0.25, 0.5) == 1.125

    def test_identity_detects_wrong_brier_weight(self):
        wrong_weight_repo = self._make_wrong_weight_repo()
        binding, = SpecRegistry().collect(RewardFormula.compose)
        node, = binding.relation.tests
        result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--color=no', node], cwd=wrong_weight_repo, capture_output=True, text=True, timeout=60)
        assert result.returncode == pytest.ExitCode.TESTS_FAILED, result.stdout + result.stderr
        assert f'FAILED {node}' in result.stdout
        assert 'Fraction.from_float(reward)' in result.stdout
