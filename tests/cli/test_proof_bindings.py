"""External contract tests for Microscopium binding collection without policy files."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestProofBindings(unittest.TestCase):
    def _run_collector(self, root: Path, *, block_policy: bool, cwd: Path) -> subprocess.CompletedProcess[str]:
        guard = (
            "import builtins, io\n"
            "_real_open = io.open\n"
            "def _guarded_open(file, *args, **kwargs):\n"
            "    if str(file).endswith('proof_policy.json'):\n"
            "        raise AssertionError('proof_policy.json must not be read')\n"
            "    return _real_open(file, *args, **kwargs)\n"
            "builtins.open = _guarded_open\n"
            "io.open = _guarded_open\n"
            if block_policy
            else ""
        )
        script = (
            guard
            + "import importlib.util, json, sys\n"
            + f"spec = importlib.util.spec_from_file_location('proof_bindings_under_test', {str(ROOT / 'cygnus' / 'cli' / 'proof_bindings.py')!r})\n"
            + "module = importlib.util.module_from_spec(spec)\n"
            + "spec.loader.exec_module(module)\n"
            + "ProofBindings = module.ProofBindings\n"
            + f"from pathlib import Path\n"
            + f"collector = ProofBindings(Path({str(root)!r}))\n"
            + "bindings = collector.collect()\n"
            + "rows = sorted(({\n"
            + "    'id': b.relation.id if b.relation else None,\n"
            + "    'target': f'{b.function.__module__}.{b.function.__qualname__}',\n"
            + "    'theorem': b.lean.theorem if b.lean else None,\n"
            + "    'module': b.lean.module if b.lean else None,\n"
            + "    'project': b.lean.project if b.lean else None,\n"
            + "    'tests': list(b.relation.tests) if b.relation else [],\n"
            + "    'file': Path(b.function.__code__.co_filename).resolve().as_posix(),\n"
            + "} for b in bindings), key=lambda r: (r['id'] or '', r['target']))\n"
            + "print(json.dumps({'projects': {k: str(v) for k, v in collector.projects.items()}, 'rows': rows}))\n"
        )
        return subprocess.run(
            [sys.executable, "-c", script],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )

    def _write_fixture_package(self, root: Path) -> None:
        package = root / "cygnus"
        (package / "unlisted").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "unlisted" / "__init__.py").write_text("")
        (package / "unlisted" / "rules.py").write_text(
            "from microscopium import Lean, Relation, check\n"
            "\n"
            "@check(Lean(project='cygnus', module='Frontier.Bridge.RewardIdentity', theorem='Frontier.est_reward_simplify_of_valid'),\n"
            "       relation=Relation(id='fixture.unlisted_rule', property='unlisted function', mapping={'x': 'x'}, tests=('tests/test_fixture.py::test_rule',)))\n"
            "def measure(x):\n"
            "    return x\n"
            "\n"
            "class Holder:\n"
            "    @property\n"
            "    @check(Lean(project='cygnus', module='Frontier.Mechanism.Reward', theorem='Frontier.Mechanism.impute_cons'),\n"
            "           relation=Relation(id='fixture.property_rule', property='property binding', mapping={'x': 'self.x'}, tests=('tests/test_fixture.py::test_prop',)))\n"
            "    def value(self):\n"
            "        return 1\n"
        )

    def test_production_bindings_collected_without_policy_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run_collector(ROOT, block_policy=True, cwd=Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(payload["projects"], {"cygnus": str(ROOT / "proofs")})
            rows = payload["rows"]
            self.assertEqual(len(rows), 83)
            self.assertEqual(len({row["id"] for row in rows}), 83)
            self.assertEqual(len({row["target"] for row in rows}), 61)
            self.assertEqual(len({row["theorem"] for row in rows if row["theorem"]}), 55)
            ids = {row["id"] for row in rows}
            self.assertIn("reward.brier_term", ids)
            self.assertIn("reward.compose", ids)
            self.assertIn("training.estimator.squared_signal_to_noise.grid_t4_snr_identity", ids)
            package = (ROOT / "cygnus").resolve().as_posix() + "/"
            for row in rows:
                self.assertTrue(row["file"].startswith(package), row["file"])
                self.assertTrue(row["tests"], row["id"])

    def test_fixture_bindings_collected_without_policy_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self._write_fixture_package(root)
            result = self._run_collector(root, block_policy=True, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(payload["projects"], {"cygnus": str(root / "proofs")})
            rows = payload["rows"]
            self.assertEqual([row["id"] for row in rows], ["fixture.property_rule", "fixture.unlisted_rule"])
            self.assertEqual(rows[1]["target"], "cygnus.unlisted.rules.measure")
            self.assertEqual(rows[0]["target"], "cygnus.unlisted.rules.Holder.value")

    def test_policy_file_on_disk_is_never_opened_for_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self._write_fixture_package(root)
            scripts = root / "cygnus" / "cli"
            scripts.mkdir()
            (scripts / "proof_policy.json").write_text("{not valid json", encoding="utf-8")
            result = self._run_collector(root, block_policy=True, cwd=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(len(payload["rows"]), 2)

    def test_broken_module_error_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self._write_fixture_package(root)
            (root / "cygnus" / "broken.py").write_text('raise ValueError("broken binding")\n')
            result = self._run_collector(root, block_policy=True, cwd=root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("broken binding", result.stderr)


if __name__ == "__main__":
    unittest.main()
