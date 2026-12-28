"""The repository validation facade and its pull-request CI wiring.

These tests drive ``.github/scripts/validate.py`` as a maintainer and as CI do: through
its command line, in temporary repository roots, with no network, remote
instance, personal worktree, or GitHub write access.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / ".github" / "scripts" / "validate.py"
WORKFLOW = ROOT / ".github" / "workflows" / "validate.yml"
STABLE_CHECKS = {
    "python-tests",
    "shell-syntax",
    "proof",
}
SHARED_CONTRACT_TESTS = (
    "tests/adapters/test_arm_launcher_wiring.py",
    "tests/adapters/test_arm_record_precheck.py",
    "tests/adapters/test_arm_delegation.py",
    "tests/adapters/test_arm_deployment_file.py",
    "tests/adapters/test_two_arms.py",
)


class FacadeHarness:
    """Build temporary repository roots and drive the validation facade."""

    def make_root(self, tmp_path: Path) -> Path:
        """A minimal repository root carrying the real facade script."""
        root = tmp_path / "repo"
        (root / ".github" / "scripts").mkdir(parents=True)
        (root / ".githooks").mkdir(parents=True)
        (root / "tests").mkdir(parents=True)
        for name in (
            "validate.py",
            "check_support.py",
        ):
            shutil.copy(
                ROOT / ".github" / "scripts" / name, root / ".github" / "scripts" / name
            )
        return root

    def run_facade(
        self,
        root: Path, *args: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(root / ".github" / "scripts" / "validate.py"), *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

    def run_json(
        self, root: Path, *args: str
    ) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = self.run_facade(root, *args, "--json")
        assert result.stdout.strip(), result.stderr
        return result, json.loads(result.stdout)

    def git(self, root: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def init_git_repo(self, root: Path) -> None:
        self.git(root, "init", "-q")
        self.git(root, "config", "user.email", "test@example.com")
        self.git(root, "config", "user.name", "Test")
        self.git(root, "add", "-A")
        self.git(root, "commit", "-q", "-m", "base")

    def checks_by_name(self, payload: dict) -> dict[str, dict]:
        return {check["name"]: check for check in payload["checks"]}


PROOF_MARKER_CONFIG = (
    "[tool.pytest.ini_options]\n"
    'markers = ["proof: Lean proof audit tests"]\n'
)


class TestMovedEntrypoints(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_ticket_selects_governance_and_proof_suites(self):
        tmp_path = self._tmp_path
        harness = FacadeHarness()
        root = harness.make_root(tmp_path)
        suites = (
            "test_validate.py",
            "test_proof_preparation.py",
            "audit/test_audit.py",
            "cli/test_cli.py",
            "launcher/test_launcher.py",
            "test_install_hooks.py",
        )
        for suite in suites:
            target = root / "tests" / suite
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def test_ok(): pass\n")
        harness.init_git_repo(root)
        for source in (
            ".github/scripts/check_support.py",
            "proofs/tools/prepare_proofs.py",
            "proofs/verifiers/recompute.py",
            "cygnus/cli/main.py",
            "cygnus/launcher/run.py",
            ".githooks/install.sh",
        ):
            target = root / source
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a") as output:
                output.write("# changed\n")
        result, payload = harness.run_json(root, "--scope", "ticket")
        assert result.returncode == 0, result.stdout + result.stderr
        command = harness.checks_by_name(payload)["python-tests"]["command"]
        assert all(f"tests/{suite}" in command for suite in suites)


class TestValidate(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_full_scope_selects_every_registered_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "pyproject.toml").write_text(PROOF_MARKER_CONFIG)
        (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
        (root / "tests" / "test_proof_ok.py").write_text(
            "import pytest\n"
        "pytestmark = pytest.mark.proof\n"
        "\n"
        "def test_proof_ok():\n"
        "    assert True\n"
        )

        result, payload = FacadeHarness().run_json(root, "--scope", "full")

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["scope"] == "full"
        assert {check["name"] for check in payload["checks"]} == STABLE_CHECKS
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "passed"
        assert by_name["proof"]["status"] == "passed"
        assert by_name["shell-syntax"]["status"] == "skipped"
        assert by_name["shell-syntax"]["reason"]

    def test_proof_scope_selects_only_the_proof_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)

        result, payload = FacadeHarness().run_json(root, "--scope", "proof")

        assert [check["name"] for check in payload["checks"]] == ["proof"]
        # No proof tests collected is a failed proof check, never green.
        assert result.returncode != 0
        assert payload["checks"][0]["status"] == "failed"
        assert "no proof" in payload["checks"][0]["reason"]

    def test_ticket_scope_runs_only_targeted_tests(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
        (root / "tests" / "test_other.py").write_text("def test_other():\n    assert True\n")
        FacadeHarness().init_git_repo(root)
        (root / "tests" / "test_changed.py").write_text("def test_changed():\n    assert True\n")

        result, payload = FacadeHarness().run_json(root, "--scope", "ticket", "--base", "HEAD")

        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "passed"
        command = by_name["python-tests"]["command"]
        assert any("tests/test_changed.py" in part for part in command)
        assert not any("tests/test_ok.py" in part for part in command)
        assert not any("tests/test_other.py" in part for part in command)
        # Proof checks are not part of the fast ticket scope.
        assert "proof" not in by_name

    def test_ticket_scope_skips_python_tests_when_nothing_changed(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")
        FacadeHarness().init_git_repo(root)

        result, payload = FacadeHarness().run_json(root, "--scope", "ticket", "--base", "HEAD")

        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "skipped"
        assert "no targeted tests" in by_name["python-tests"]["reason"]

    def test_merge_scope_runs_affected_and_shared_contract_tests(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        for relative in SHARED_CONTRACT_TESTS:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def test_contract():\n    assert True\n")
        FacadeHarness().init_git_repo(root)
        (root / "tests" / "test_affected.py").write_text("def test_affected():\n    assert True\n")

        result, payload = FacadeHarness().run_json(root, "--scope", "merge", "--base", "HEAD")

        assert result.returncode == 0, result.stdout + result.stderr
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "passed"
        command = by_name["python-tests"]["command"]
        assert any("tests/test_affected.py" in part for part in command)
        for relative in SHARED_CONTRACT_TESTS:
            assert any(relative in part for part in command), relative

    def test_skipped_check_is_never_reported_as_passed(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)

        result, payload = FacadeHarness().run_json(
            root, "--scope", "full", "--check", "shell-syntax"
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["summary"]["passed"] == 0
        assert payload["summary"]["skipped"] == 1
        for check in payload["checks"]:
            assert check["status"] == "skipped"
            assert check["reason"]

        text = FacadeHarness().run_facade(
            root, "--scope", "full", "--check", "shell-syntax"
        )
        assert text.returncode == 0
        assert "SKIPPED" in text.stdout
        assert "PASSED" not in text.stdout

    def test_unknown_check_name_is_rejected(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)

        result = FacadeHarness().run_facade(root, "--scope", "full", "--check", "no-such-check")

        assert result.returncode == 2
        assert "no-such-check" in result.stderr

    def test_broken_python_test_is_rejected_by_python_tests_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "tests" / "test_broken.py").write_text(
            "def test_broken():\n    assert 1 == 2\n"
        )

        result, payload = FacadeHarness().run_json(root, "--scope", "full", "--check", "python-tests")

        assert result.returncode != 0
        assert payload["checks"][0]["name"] == "python-tests"
        assert payload["checks"][0]["status"] == "failed"

    def test_malformed_shell_script_is_rejected_by_shell_syntax_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / ".githooks" / "broken.sh").write_text("#!/usr/bin/env bash\nif true; then\n  echo hi\n")

        result, payload = FacadeHarness().run_json(root, "--scope", "full", "--check", "shell-syntax")

        assert result.returncode != 0
        assert payload["checks"][0]["name"] == "shell-syntax"
        assert payload["checks"][0]["status"] == "failed"
        assert "broken.sh" in payload["checks"][0]["output"]

    def test_valid_shell_script_passes_shell_syntax_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / ".githooks" / "good.sh").write_text("#!/usr/bin/env bash\nif true; then\n  echo hi\nfi\n")

        result, payload = FacadeHarness().run_json(root, "--scope", "full", "--check", "shell-syntax")

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["checks"][0]["status"] == "passed"

    def test_failures_are_aggregated_across_selected_checks(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "tests" / "test_broken.py").write_text(
            "def test_broken():\n    assert False\n"
        )
        (root / ".githooks" / "broken.sh").write_text("#!/usr/bin/env bash\nif true; then\n")
        (root / ".githooks" / "good.sh").write_text("#!/usr/bin/env bash\necho ok\n")

        result, payload = FacadeHarness().run_json(
            root, "--scope", "full", "--check", "python-tests", "--check", "shell-syntax"
        )

        assert result.returncode == 1
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "failed"
        assert by_name["shell-syntax"]["status"] == "failed"
        assert payload["summary"]["failed"] == 2

    def test_one_failing_check_fails_the_run_while_others_pass(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "tests" / "test_broken.py").write_text(
            "def test_broken():\n    assert False\n"
        )
        (root / ".githooks" / "good.sh").write_text("#!/usr/bin/env bash\necho ok\n")

        result, payload = FacadeHarness().run_json(
            root, "--scope", "full", "--check", "python-tests", "--check", "shell-syntax"
        )

        assert result.returncode == 1
        by_name = FacadeHarness().checks_by_name(payload)
        assert by_name["python-tests"]["status"] == "failed"
        assert by_name["shell-syntax"]["status"] == "passed"
        assert payload["summary"]["passed"] == 1
        assert payload["summary"]["failed"] == 1

    def test_repository_shell_scripts_pass_shell_syntax_check(self):
        result, payload = FacadeHarness().run_json(ROOT, "--scope", "full", "--check", "shell-syntax")

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["checks"][0]["status"] == "passed"
        assert "install.sh" in payload["checks"][0]["output"]

    def test_ci_workflow_runs_the_same_facade_for_every_check(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        _, payload = FacadeHarness().run_json(root, "--scope", "full")
        full_checks = {check["name"] for check in payload["checks"]}

        workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

        triggers = workflow.get("on", workflow.get(True))
        assert "pull_request" in triggers

        jobs = workflow["jobs"]
        assert {job.get("name", key) for key, job in jobs.items()} == full_checks

        for key, job in jobs.items():
            name = job.get("name", key)
            assert name in STABLE_CHECKS
            steps = job["steps"]
            runs = [step.get("run", "") for step in steps]
            assert any("uv sync" in command for command in runs), name
            assert any(
                "uv run python .github/scripts/validate.py" in command
                and "--scope full" in command
                and f"--check {name}" in command
                for command in runs
            ), name
            joined = yaml.safe_dump(job)
            for forbidden in ("claude", "pr-agent", "secrets.", "api_key", "openai", "anthropic"):
                assert forbidden not in joined.lower(), (name, forbidden)

    def test_existing_ai_review_workflows_are_preserved(self):
        assert (ROOT / ".github" / "workflows" / "claude-code.yml").is_file()
        assert (ROOT / ".github" / "workflows" / "ai-review.yml").is_file()

    def test_facade_does_not_reference_remote_or_personal_paths(self):
        source = VALIDATE.read_text(encoding="utf-8")
        for forbidden in ("/Users/", "openbayes", "ssh ", "http://", "https://"):
            assert forbidden not in source

    def test_python_tests_check_excludes_proof_marked_tests(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "pyproject.toml").write_text(PROOF_MARKER_CONFIG)
        (root / "tests" / "test_plain.py").write_text("def test_plain():\n    assert True\n")
        (root / "tests" / "test_proof_marked.py").write_text(
            "import pytest\n"
        "pytestmark = pytest.mark.proof\n"
        "\n"
        "def test_proof():\n"
        "    assert False\n"
        )

        result, payload = FacadeHarness().run_json(root, "--scope", "full", "--check", "python-tests")

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["checks"][0]["status"] == "passed"
        command = payload["checks"][0]["command"]
        assert any("not proof" in part for part in command)

    def test_proof_check_runs_only_proof_marked_tests(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "pyproject.toml").write_text(PROOF_MARKER_CONFIG)
        (root / "tests" / "test_plain.py").write_text("def test_plain():\n    assert False\n")
        (root / "tests" / "test_proof_marked.py").write_text(
            "import pytest\n"
        "pytestmark = pytest.mark.proof\n"
        "\n"
        "def test_proof():\n"
        "    assert True\n"
        )

        result, payload = FacadeHarness().run_json(root, "--scope", "proof")

        assert result.returncode == 0, result.stdout + result.stderr
        assert payload["checks"][0]["status"] == "passed"
        command = payload["checks"][0]["command"]
        assert any("proof" in part for part in command)

    def test_proof_check_fails_when_a_proof_marked_test_fails(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "pyproject.toml").write_text(PROOF_MARKER_CONFIG)
        (root / "tests" / "test_proof_marked.py").write_text(
            "import pytest\n"
        "pytestmark = pytest.mark.proof\n"
        "\n"
        "def test_proof():\n"
        "    assert False\n"
        )

        result, payload = FacadeHarness().run_json(root, "--scope", "proof")

        assert result.returncode != 0
        assert payload["checks"][0]["status"] == "failed"

    def test_repository_proof_marker_selects_only_proof_audits(self):
        proof = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "proof"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proof.returncode == 0, proof.stdout + proof.stderr
        collected = [line for line in proof.stdout.splitlines() if "::test_" in line]
        assert collected, proof.stdout
        assert all("tests/audit/test_frontier_" in line for line in collected), collected

        ordinary = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "not proof"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ordinary.returncode == 0, ordinary.stdout + ordinary.stderr
        assert "tests/audit/test_frontier_" not in ordinary.stdout

    def test_proof_check_fails_when_no_proof_tests_are_collected(self):
        tmp_path = self._tmp_path
        root = FacadeHarness().make_root(tmp_path)
        (root / "pyproject.toml").write_text(PROOF_MARKER_CONFIG)
        (root / "tests" / "test_plain.py").write_text("def test_plain():\n    assert True\n")

        result, payload = FacadeHarness().run_json(root, "--scope", "proof")

        assert result.returncode != 0
        assert payload["checks"][0]["name"] == "proof"
        assert payload["checks"][0]["status"] == "failed"
        assert "no proof" in payload["checks"][0]["reason"]
