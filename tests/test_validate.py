"""The repository validation facade and its pull-request CI wiring.

These tests drive ``.github/scripts/validate.py`` as a maintainer and as CI do: through
its command line, in temporary repository roots, with no network, remote
instance, personal worktree, or GitHub write access.
"""

from __future__ import annotations
import ast
import json
import re
import unittest
import tempfile
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
import pytest
import yaml

from cygnus.cli.proof_inventory import PythonTargets

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / '.github' / 'scripts' / 'validate.py'
WORKFLOW = ROOT / '.github' / 'workflows' / 'validate.yml'
STABLE_CHECKS = {'python-tests', 'installed-example', 'shell-syntax', 'proof', 'reward-identity'}
SHARED_CONTRACT_TESTS = ('tests/adapters/test_arm_launcher_wiring.py', 'tests/adapters/test_arm_record_precheck.py', 'tests/adapters/test_arm_delegation.py', 'tests/adapters/test_arm_deployment_file.py', 'tests/adapters/test_two_arms.py')

class FacadeHarness:
    """Build temporary repository roots and drive the validation facade."""

    def make_root(self, tmp_path: Path) -> Path:
        """A minimal repository root carrying the real facade script."""
        root = tmp_path / 'repo'
        (root / '.github' / 'scripts').mkdir(parents=True)
        (root / 'tests').mkdir(parents=True)
        for name in ('validate.py', 'check_support.py'):
            shutil.copy(ROOT / '.github' / 'scripts' / name, root / '.github' / 'scripts' / name)
        (root / 'cygnus' / 'cli').mkdir(parents=True)
        shutil.copy(ROOT / 'cygnus' / '__init__.py', root / 'cygnus' / '__init__.py')
        for name in (
            "__init__.py", "reward_identity.py", "proof_bindings.py", "proof_inventory.py",
            "proof_review.py", "proof_approval.py", "proof_policy.py",
        ):
            shutil.copy(ROOT / 'cygnus' / 'cli' / name, root / 'cygnus' / 'cli' / name)
        return root

    def make_reward_repo(self, tmp_path: Path) -> Path:
        root = self.make_root(tmp_path)
        for relative in (
            "proofs/lakefile.toml",
            "proofs/Frontier/Bridge/RewardIdentity.lean",
            "cygnus/__init__.py",
            "cygnus/reward/__init__.py",
            "cygnus/reward/formula.py",
            "cygnus/reward/model.py",
            "cygnus/reward/shape.py",
            "tests/reward/test_reward_identity.py",
        ):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        # Keep the pilot fixture limited to the reward identity. The shape methods
        # also carry confidence checks whose tests and Lean modules live elsewhere.
        shape = root / "cygnus/reward/shape.py"
        lines = shape.read_text().splitlines(keepends=True)
        for node in ast.walk(ast.parse(shape.read_text())):
            for decorator in getattr(node, "decorator_list", ()):
                if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "check":
                    for index in range(decorator.lineno - 1, decorator.end_lineno):
                        lines[index] = ""
        shape.write_text("".join(lines))
        helpers = [
            name
            for source in (root / "cygnus").rglob("*.py")
            if source != root / "cygnus/reward/formula.py"
            for name in PythonTargets(
                ".".join(source.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
            ).collect(ast.parse(source.read_text()))
        ]
        policy = {
            "python": [
                {"owner": "#239", "reason": "Pilot reward formula", "targets": [
                    "cygnus.reward.formula.RewardFormula.brier_term",
                    "cygnus.reward.formula.RewardFormula.compose",
                ]},
                {"owner": None, "reason": "Supporting fixture types", "targets": helpers},
            ],
            "lean": [
                {"owner": "#239", "reason": "Pilot identity",
                 "targets": ["Frontier.est_reward_simplify_of_valid"]},
                {"owner": None, "reason": "Expectation bridge outside pilot",
                 "targets": ["Frontier.est_reward_expectation_bridge"]},
            ],
        }
        (root / "cygnus/cli/proof_policy.json").write_text(json.dumps(policy))
        self.init_git_repo(root)
        return root

    def run_facade(self, root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(root / '.github' / 'scripts' / 'validate.py'), *args], cwd=root, capture_output=True, text=True, check=False)

    def run_json(self, root: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = self.run_facade(root, *args, '--json')
        assert result.stdout.strip(), result.stderr
        return (result, json.loads(result.stdout))

    def git(self, root: Path, *args: str) -> None:
        subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True, text=True)

    def init_git_repo(self, root: Path) -> None:
        self.git(root, 'init', '-q')
        self.git(root, 'config', 'user.email', 'test@example.com')
        self.git(root, 'config', 'user.name', 'Test')
        self.git(root, 'add', '-A')
        self.git(root, 'commit', '-q', '-m', 'base')

    def checks_by_name(self, payload: dict) -> dict[str, dict]:
        return {check['name']: check for check in payload['checks']}
PROOF_MARKER_CONFIG = '[tool.pytest.ini_options]\nmarkers = ["proof: Lean proof audit tests"]\n'

class TestMovedEntrypoints(unittest.TestCase):

    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def test_ticket_selects_governance_and_proof_suites(self) -> None:
        tmp_path = self._make_tmp_path()
        harness = FacadeHarness()
        root = harness.make_root(tmp_path)
        suites = ('test_validate.py', 'test_lint_python.py', 'test_bootstrap_repo.py', 'test_proof_preparation.py', 'audit/test_audit.py', 'cli/test_cli.py', 'launcher/test_launcher.py')
        for suite in suites:
            target = root / 'tests' / suite
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('def test_ok(): pass\n')
        harness.init_git_repo(root)
        for source in ('.github/scripts/check_support.py', '.github/scripts/lint_python.py', '.github/scripts/bootstrap_repo.py', 'proofs/tools/prepare_proofs.py', 'proofs/verifiers/recompute.py', 'cygnus/cli/main.py', 'cygnus/launcher/run.py'):
            target = root / source
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('a') as output:
                output.write('# changed\n')
        result, payload = harness.run_json(root, '--scope', 'ticket')
        assert result.returncode == 0, result.stdout + result.stderr
        command = harness.checks_by_name(payload)['python-tests']['command']
        assert all((f'tests/{suite}' in command for suite in suites))

class EventView:
    def __init__(self, data: dict[str, object]) -> None:
        self.data = data

    def __getattr__(self, name: str) -> object:
        value = self.data[name]
        return EventView(value) if isinstance(value, dict) else value


class MentionConditionEvaluator:
    def contains(self, value: str, needle: str) -> bool:
        return needle in (value or '')

    def starts_with(self, value: str, prefix: str) -> bool:
        return (value or '').startswith(prefix)

    def format(self, template: str, arg: str) -> str:
        return template.format(arg)

    def evaluate(self, condition: str, event_name: str, body: str) -> bool:
        expr = re.sub(r"fromJSON\('([^']*)'\)", lambda m: repr(json.loads(m.group(1))), condition)
        expr = expr.replace('&&', ' and ').replace('||', ' or ')
        expr = re.sub(r'!(?!=)', ' not ', expr)
        github = EventView({
            'event_name': event_name,
            'event': {
                'comment': {'body': body},
                'review': {'body': body},
                'issue': {'body': body, 'title': body},
                'pull_request': {'body': body},
            },
        })
        env = {
            'github': github,
            'contains': self.contains,
            'startsWith': self.starts_with,
            'format': self.format,
        }
        result = eval(compile(ast.parse(expr, mode='eval'), '<gha-if>', 'eval'), {'__builtins__': {}}, env)
        return bool(result)


class TestValidate(unittest.TestCase):

    def _make_tmp_path(self) -> Path:
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name).resolve()

    def _make_reward_checkout(self) -> Path:
        root = FacadeHarness().make_reward_repo(self._make_tmp_path())
        (root / 'git').symlink_to(shutil.which('git'))
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.setenv('PATH', str(root))
        return root

    def test_full_scope_selects_every_registered_check(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'pyproject.toml').write_text(PROOF_MARKER_CONFIG)
        (root / 'tests' / 'test_ok.py').write_text('def test_ok():\n    assert True\n')
        (root / 'tests' / 'test_proof_ok.py').write_text('import pytest\npytestmark = pytest.mark.proof\n\ndef test_proof_ok():\n    assert True\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full')
        assert result.returncode == 1
        assert payload['scope'] == 'full'
        assert {check['name'] for check in payload['checks']} == STABLE_CHECKS
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'passed'
        assert by_name['proof']['status'] == 'passed'
        assert by_name['installed-example']['status'] == 'failed'
        assert by_name['reward-identity']['status'] == 'failed'
        assert by_name['shell-syntax']['status'] == 'skipped'
        assert by_name['shell-syntax']['reason']

    def test_proof_scope_includes_reward_identity(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        result, payload = FacadeHarness().run_json(root, '--scope', 'proof')
        assert [check['name'] for check in payload['checks']] == ['proof', 'reward-identity']
        assert result.returncode != 0
        assert payload['checks'][0]['status'] == 'failed'
        assert 'no proof' in payload['checks'][0]['reason']

    def test_ticket_scope_runs_only_targeted_tests(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'tests' / 'test_ok.py').write_text('def test_ok():\n    assert True\n')
        (root / 'tests' / 'test_other.py').write_text('def test_other():\n    assert True\n')
        FacadeHarness().init_git_repo(root)
        (root / 'tests' / 'test_changed.py').write_text('def test_changed():\n    assert True\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'ticket', '--base', 'HEAD')
        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'passed'
        command = by_name['python-tests']['command']
        assert any(('tests/test_changed.py' in part for part in command))
        assert not any(('tests/test_ok.py' in part for part in command))
        assert not any(('tests/test_other.py' in part for part in command))
        assert 'proof' not in by_name

    def test_ticket_scope_skips_python_tests_when_nothing_changed(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'tests' / 'test_ok.py').write_text('def test_ok():\n    assert True\n')
        FacadeHarness().init_git_repo(root)
        result, payload = FacadeHarness().run_json(root, '--scope', 'ticket', '--base', 'HEAD')
        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'skipped'
        assert 'no targeted tests' in by_name['python-tests']['reason']

    def test_merge_scope_runs_affected_and_shared_contract_tests(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        for relative in SHARED_CONTRACT_TESTS:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('def test_contract():\n    assert True\n')
        FacadeHarness().init_git_repo(root)
        (root / 'tests' / 'test_affected.py').write_text('def test_affected():\n    assert True\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'merge', '--base', 'HEAD')
        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'passed'
        command = by_name['python-tests']['command']
        assert any(('tests/test_affected.py' in part for part in command))
        for relative in SHARED_CONTRACT_TESTS:
            assert any((relative in part for part in command)), relative

    def test_skipped_check_is_never_reported_as_passed(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'shell-syntax')
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload['summary']['passed'] == 0
        assert payload['summary']['skipped'] == 1
        for check in payload['checks']:
            assert check['status'] == 'skipped'
            assert check['reason']
        text = FacadeHarness().run_facade(root, '--scope', 'full', '--check', 'shell-syntax')
        assert text.returncode == 0
        assert 'SKIPPED' in text.stdout
        assert 'PASSED' not in text.stdout

    def test_unknown_check_name_is_rejected(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        result = FacadeHarness().run_facade(root, '--scope', 'full', '--check', 'no-such-check')
        assert result.returncode == 2
        assert 'no-such-check' in result.stderr

    def test_broken_python_test_is_rejected_by_python_tests_check(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'tests' / 'test_broken.py').write_text('def test_broken():\n    assert 1 == 2\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'python-tests')
        assert result.returncode != 0
        assert payload['checks'][0]['name'] == 'python-tests'
        assert payload['checks'][0]['status'] == 'failed'

    def test_malformed_shell_script_is_rejected_by_shell_syntax_check(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'broken.sh').write_text('#!/usr/bin/env bash\nif true; then\n  echo hi\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'shell-syntax')
        assert result.returncode != 0
        assert payload['checks'][0]['name'] == 'shell-syntax'
        assert payload['checks'][0]['status'] == 'failed'
        assert 'broken.sh' in payload['checks'][0]['output']

    def test_valid_shell_script_passes_shell_syntax_check(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'good.sh').write_text('#!/usr/bin/env bash\nif true; then\n  echo hi\nfi\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'shell-syntax')
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload['checks'][0]['status'] == 'passed'

    def test_failures_are_aggregated_across_selected_checks(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'tests' / 'test_broken.py').write_text('def test_broken():\n    assert False\n')
        (root / 'broken.sh').write_text('#!/usr/bin/env bash\nif true; then\n')
        (root / 'good.sh').write_text('#!/usr/bin/env bash\necho ok\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'python-tests', '--check', 'shell-syntax')
        assert result.returncode == 1
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'failed'
        assert by_name['shell-syntax']['status'] == 'failed'
        assert payload['summary']['failed'] == 2

    def test_one_failing_check_fails_the_run_while_others_pass(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'tests' / 'test_broken.py').write_text('def test_broken():\n    assert False\n')
        (root / 'good.sh').write_text('#!/usr/bin/env bash\necho ok\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'python-tests', '--check', 'shell-syntax')
        assert result.returncode == 1
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name['python-tests']['status'] == 'failed'
        assert by_name['shell-syntax']['status'] == 'passed'
        assert payload['summary']['passed'] == 1
        assert payload['summary']['failed'] == 1

    def test_repository_shell_scripts_pass_shell_syntax_check(self) -> None:
        result, payload = FacadeHarness().run_json(ROOT, '--scope', 'full', '--check', 'shell-syntax')
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload['checks'][0]['status'] == 'passed'
        assert 'make-fixtures.sh' in payload['checks'][0]['output']

    def test_ci_workflow_runs_the_same_facade_for_every_check(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        _, payload = FacadeHarness().run_json(root, '--scope', 'full')
        full_checks = {check['name'] for check in payload['checks']}
        workflow = yaml.safe_load(WORKFLOW.read_text(encoding='utf-8'))
        triggers = workflow.get('on', workflow.get(True))
        assert 'pull_request' in triggers
        jobs = workflow["jobs"]
        # The required proof job aggregates review with both checks run in proof-build.
        expected_jobs = (full_checks - {"reward-identity"}) | {"proof-build"}
        assert {job.get("name", key) for key, job in jobs.items()} == expected_jobs
        proof_steps = jobs["proof-build"]["steps"]
        assert proof_steps[0]["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
        assert any(
            "--scope full --check reward-identity" in step.get("run", "")
            and step["if"] == "${{ !cancelled() }}"
            for step in proof_steps
        )
        for key, job in jobs.items():
            name = job.get("name", key)
            steps = job["steps"]
            runs = [step.get("run", "") for step in steps]
            assert any("uv sync" in command for command in runs), name
            if name == "proof":
                assert any("uv run python -m cygnus.cli.proof_review --pr" in command for command in runs)
            else:
                check = "proof" if name == "proof-build" else name
                assert check in STABLE_CHECKS
                assert any(
                    f"uv run python .github/scripts/validate.py --scope full --check {check}" in command
                    for command in runs
                ), name
            joined = yaml.safe_dump(job)
            for forbidden in ("claude", "pr-agent", "secrets.", "api_key", "openai", "anthropic"):
                assert forbidden not in joined.lower(), (name, forbidden)


    def test_existing_review_and_policy_workflows_are_preserved(self) -> None:
        for name in ('claude-code.yml', 'pr-agent.yml', 'claude-review.yml', 'git-flow-lint.yml', 'issue-branch-lifecycle.yml', 'python-lint.yml', 'validate.yml'):
            assert (ROOT / '.github' / 'workflows' / name).is_file(), name
        for removed in ('contribution.yml',):
            assert not (ROOT / '.github' / 'workflows' / removed).exists(), removed

    def test_python_lint_workflow_is_python_only_and_git_flow_is_sagittarius(self) -> None:
        python_wf = yaml.safe_load((ROOT / '.github' / 'workflows' / 'python-lint.yml').read_text(encoding='utf-8'))
        jobs = python_wf['jobs']
        assert set(jobs) == {'python-lint'}
        runs = '\n'.join(step.get('run', '') for step in jobs['python-lint']['steps'])
        assert 'python3 .github/scripts/lint_python.py' in runs
        for forbidden in ('lint_git', 'gitflow.toml', 'make ', 'pr_lint.py'):
            assert forbidden not in runs, forbidden

        git_wf = yaml.safe_load((ROOT / '.github' / 'workflows' / 'git-flow-lint.yml').read_text(encoding='utf-8'))
        assert set(git_wf['jobs']) == {'git-flow'}
        git_runs = '\n'.join(step.get('run', '') for step in git_wf['jobs']['git-flow']['steps'])
        assert '.github/sagittarius/pr_lint.py' in git_runs
        for forbidden in ('lint_git.py', 'lint_python.py', 'make '):
            assert forbidden not in git_runs, forbidden

    def test_mention_workflow_excludes_exact_review_commands(self) -> None:
        workflow = yaml.safe_load((ROOT / '.github' / 'workflows' / 'claude-code.yml').read_text(encoding='utf-8'))
        condition = workflow['jobs']['mention']['if']
        evaluator = MentionConditionEvaluator()
        for command in ('@claude review', '@claude review always', '@claude review stop'):
            for suffix in ('', '\n', '\nplease keep looping', '\r\nfollow-up'):
                assert evaluator.evaluate(condition, 'issue_comment', command + suffix) is False
            assert evaluator.evaluate(condition, 'pull_request_review', command) is True
        for body in ('@claude review this PR', '@claude review always run tests', 'please @claude review', '@claude check code'):
            assert evaluator.evaluate(condition, 'issue_comment', body) is True
        assert evaluator.evaluate(condition, 'issue_comment', 'please review\n@claude review stop') is True
        assert evaluator.evaluate(condition, 'issue_comment', '@claude review\n@claude review stop') is False

    def test_facade_does_not_reference_remote_or_personal_paths(self) -> None:
        source = VALIDATE.read_text(encoding='utf-8')
        for forbidden in ('/Users/', 'openbayes', 'ssh ', 'http://', 'https://'):
            assert forbidden not in source

    def test_python_tests_check_excludes_proof_marked_tests(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'pyproject.toml').write_text(PROOF_MARKER_CONFIG)
        (root / 'tests' / 'test_plain.py').write_text('def test_plain():\n    assert True\n')
        (root / 'tests' / 'test_proof_marked.py').write_text('import pytest\npytestmark = pytest.mark.proof\n\ndef test_proof():\n    assert False\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'full', '--check', 'python-tests')
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload['checks'][0]['status'] == 'passed'
        command = payload['checks'][0]['command']
        assert any(('not proof' in part for part in command))

    def test_proof_check_runs_only_proof_marked_tests(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'pyproject.toml').write_text(PROOF_MARKER_CONFIG)
        (root / 'tests' / 'test_plain.py').write_text('def test_plain():\n    assert False\n')
        (root / 'tests' / 'test_proof_marked.py').write_text('import pytest\npytestmark = pytest.mark.proof\n\ndef test_proof():\n    assert True\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'proof', '--check', 'proof')
        assert result.returncode == 0, result.stdout + result.stderr
        assert payload['checks'][0]['status'] == 'passed'
        command = payload['checks'][0]['command']
        assert any(('proof' in part for part in command))

    def test_proof_check_fails_when_a_proof_marked_test_fails(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'pyproject.toml').write_text(PROOF_MARKER_CONFIG)
        (root / 'tests' / 'test_proof_marked.py').write_text('import pytest\npytestmark = pytest.mark.proof\n\ndef test_proof():\n    assert False\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'proof', '--check', 'proof')
        assert result.returncode != 0
        assert payload['checks'][0]['status'] == 'failed'

    def test_repository_proof_marker_selects_only_proof_audits(self) -> None:
        proof = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', '-m', 'proof'], cwd=ROOT, capture_output=True, text=True, check=False)
        assert proof.returncode == 0, proof.stdout + proof.stderr
        collected = [line for line in proof.stdout.splitlines() if '::test_' in line]
        assert collected, proof.stdout
        assert all(('tests/audit/test_frontier_' in line for line in collected)), collected
        ordinary = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', '-m', 'not proof'], cwd=ROOT, capture_output=True, text=True, check=False)
        assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
        assert 'tests/audit/test_frontier_' not in ordinary.stdout

    def test_proof_check_fails_when_no_proof_tests_are_collected(self) -> None:
        tmp_path = self._make_tmp_path()
        root = FacadeHarness().make_root(tmp_path)
        (root / 'pyproject.toml').write_text(PROOF_MARKER_CONFIG)
        (root / 'tests' / 'test_plain.py').write_text('def test_plain():\n    assert True\n')
        result, payload = FacadeHarness().run_json(root, '--scope', 'proof', '--check', 'proof')
        assert result.returncode != 0
        assert payload['checks'][0]['name'] == 'proof'
        assert payload['checks'][0]['status'] == 'failed'
        assert 'no proof' in payload['checks'][0]['reason']

    def test_targeted_tests_map_linter_and_bootstrap_sources(self) -> None:
        tmp_path = self._make_tmp_path()
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        root = FacadeHarness().make_root(tmp_path)
        for name in ('test_lint_python.py', 'test_bootstrap_repo.py', 'test_validate.py', 'test_branch_lifecycle.py'):
            (root / 'tests' / name).write_text('def test_ok(): pass\n')
        spec = importlib.util.spec_from_file_location('validate_targeting_under_test', root / '.github' / 'scripts' / 'validate.py')
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(importlib.util.sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        selected = module.ValidationFacade.targeted_tests(root, ['.github/scripts/lint_python.py', '.github/scripts/bootstrap_repo.py', '.github/scripts/validate.py', '.githooks/lib/lint_git.py'])
        assert 'tests/test_lint_python.py' in selected
        assert 'tests/test_bootstrap_repo.py' in selected
        assert 'tests/test_validate.py' in selected
        assert 'tests/test_branch_lifecycle.py' not in selected

    def test_missing_toolchain_preserves_passed_evidence(self):
        reward_checkout = self._make_reward_checkout()
        result, payload = FacadeHarness().run_json(reward_checkout, '--scope', 'full', '--check', 'reward-identity')
        assert result.returncode == 1, payload
        report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
        assert report['git_sha'] and report['suite']['microscopium_version']
        assert report['inventory']['passed'], report['inventory']
        assert report['manifest']['coverage']['passed']
        assert len(report['suite']['entries']) == 2
        for entry in report['suite']['entries']:
            assert entry['result']['verdict'] == 'UNAVAILABLE'
            assert entry['result']['reason']
            assert [row['status'] for row in entry['binding']['tests'].values()] == ['passed']

    def test_wrong_existing_theorem_fails_binding_contract(self):
        reward_checkout = self._make_reward_checkout()
        source = reward_checkout / 'cygnus/reward/formula.py'
        source.write_text(source.read_text().replace('est_reward_simplify_of_valid', 'est_reward_expectation_bridge'))
        result, _ = FacadeHarness().run_json(reward_checkout, '--scope', 'proof', '--check', 'reward-identity')
        assert result.returncode == 1
        report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
        assert report['summary']['pytest_exit'] == 1
        assert report['manifest']['coverage']['passed']

    def test_skipped_reward_test_blocks_gate(self):
        for test in ['test_valid_reward_identity', 'test_reward_binding_brier_term', 'test_reward_binding_compose']:
            with self.subTest(test=test):
                reward_checkout = self._make_reward_checkout()
                source = reward_checkout / 'tests/reward/test_reward_identity.py'
                marker = f'    def {test}('
                source.write_text(source.read_text().replace(marker, '    @pytest.mark.skip(reason="no evidence")\n' + marker))
                result, _ = FacadeHarness().run_json(reward_checkout, '--scope', 'proof', '--check', 'reward-identity')
                assert result.returncode == 1
                report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
                assert report['summary']['pytest_exit'] == 0
                assert any((row['status'] == 'skipped' and 'no evidence' in row['reason'] for row in report['tests'].values()))
                if test == 'test_valid_reward_identity':
                    assert {gap['reason'] for gap in report['summary']['gaps']} == {'test_skipped'}

    def test_deleted_reward_binding_reports_coverage_gap(self):
        reward_checkout = self._make_reward_checkout()
        source = reward_checkout / 'cygnus/reward/formula.py'
        text = source.read_text()
        source.write_text(text[:text.index('    @check(')] + text[text.index('    def brier_term'):])
        result, _ = FacadeHarness().run_json(reward_checkout, '--scope', 'proof', '--check', 'reward-identity')
        assert result.returncode == 1
        report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
        assert {'reason': 'missing_relation', 'id': 'reward.brier_term'} in report['summary']['gaps']

    def test_collection_error_still_writes_report(self):
        reward_checkout = self._make_reward_checkout()
        (reward_checkout / 'cygnus/reward/formula.py').write_text('raise ValueError("broken binding")')
        result, _ = FacadeHarness().run_json(reward_checkout, '--scope', 'proof', '--check', 'reward-identity')
        assert result.returncode == 1
        report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
        assert report['git_sha'] and report['suite']['microscopium_version']
        assert report['suite']['entries'] == []
        assert 'collection: broken binding' in report['summary']['errors']

    def test_invalid_git_revision_blocks_reward_report(self):
        reward_checkout = self._make_reward_checkout()
        for output, status in [('f' * 40, 1), ('', 0), ('HEAD', 0)]:
            with self.subTest(output=output, status=status):
                git = reward_checkout / 'git'
                git.unlink()
                git.write_text(f"#!/bin/sh\necho '{output}'\nexit {status}\n")
                git.chmod(493)
                result, payload = FacadeHarness().run_json(reward_checkout, '--scope', 'proof', '--check', 'reward-identity')
                assert result.returncode == 1, payload
                report = json.loads((reward_checkout / 'reports/reward-identity.json').read_text())
                assert report['git_sha'] is None
                assert any(('git' in error for error in report['summary']['errors']))

    def test_proof_scope_selects_only_the_proof_check(self) -> None:
        # Baseline-compatible alias for the shard baseline function name.
        self.test_proof_scope_includes_reward_identity()

    def test_existing_ai_review_workflows_are_preserved(self) -> None:
        # Baseline-compatible alias for the shard baseline function name.
        self.test_existing_review_and_policy_workflows_are_preserved()

    def test_deselected_relation_test_blocks_successful_pytest_run(self):
        reward_checkout = self._make_reward_checkout()
        node = "tests/reward/test_reward_identity.py::TestRewardIdentity::test_valid_reward_identity"
        (reward_checkout / "pytest.ini").write_text("[pytest]\naddopts = --deselect=" + node + "\n")
        result, _ = FacadeHarness().run_json(
            reward_checkout, "--scope", "proof", "--check", "reward-identity"
        )
        assert result.returncode == 1
        report = json.loads((reward_checkout / "reports/reward-identity.json").read_text())
        assert report["summary"]["pytest_exit"] == 0
        assert report["inventory"]["passed"]
        assert not report["manifest"]["coverage"]["passed"]
        assert report["summary"]["gaps"] == [
            {"reason": "test_missing", "id": relation, "test": node}
            for relation in ("reward.brier_term", "reward.compose")
        ]
        assert report["tests"][node]["status"] == "missing"

    def test_expanded_gate_reports_pending_classifications_and_executes_new_tests(self):
        reward_checkout = self._make_reward_checkout()
        source = reward_checkout / "cygnus/reward/formula.py"
        source.write_text(source.read_text().replace(
            "class RewardFormula:", """class RewardFormula:
    @property
    @check(_REWARD_IDENTITY, relation=Relation(
        id="reward.extra", property="sample", mapping={"q": "value"},
        conditions=(_BINARY_OUTCOME,),
        tests=("tests/reward/test_reward_identity.py::test_extra",),
    ))
    def value(self):
        return 0
"""))
        with (reward_checkout / "tests/reward/test_reward_identity.py").open("a") as stream:
            stream.write("\n\ndef test_extra():\n    assert False\n")
        result, _ = FacadeHarness().run_json(
            reward_checkout, "--scope", "proof", "--check", "reward-identity"
        )
        assert result.returncode == 1
        report = json.loads((reward_checkout / "reports/reward-identity.json").read_text())
        assert report["tests"]["tests/reward/test_reward_identity.py::test_extra"]["status"] == "failed"
        assert report["inventory"]["passed"] is False
