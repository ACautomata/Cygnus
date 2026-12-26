"""Exercise the server submission gate against real Git refs."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


class ExperimentCheckout:
    def __init__(self, root):
        self.root = root
        self.gate = root / "scripts/check_experiment_release.sh"
        self.gate.parent.mkdir()
        shutil.copy(Path(__file__).resolve().parents[2] / "scripts" / self.gate.name, self.gate)
        self.git("init", "-q", "-b", "release/1.2.3")
        self.git("add", "scripts")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        self.sha = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def check(self):
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "check", "release"],
            cwd=self.root, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        )


@pytest.mark.parametrize("branch", ["feature/demo", "develop", "main", "hotfix/1.2.3", "release/demo"])
def test_non_release_cannot_submit_even_at_same_commit(tmp_path, branch):
    repo = ExperimentCheckout(tmp_path)
    repo.git("update-ref", "refs/remotes/origin/release/1.2.3", repo.sha)
    repo.git("switch", "-qc", branch)
    result = repo.check()
    assert result.returncode == 2
    assert branch in result.stderr


def test_release_submission_identifies_exact_clean_source(tmp_path):
    repo = ExperimentCheckout(tmp_path)
    result = repo.check()
    assert result.returncode == 0
    assert f"release/1.2.3 {repo.sha}" in result.stdout
    (tmp_path / "uncommitted.py").touch()
    assert repo.check().returncode == 2
    repo.git("add", "uncommitted.py")
    assert repo.check().returncode == 2


def test_frozen_server_checkout_needs_exact_remote_release_tip(tmp_path):
    repo = ExperimentCheckout(tmp_path)
    repo.git("switch", "-q", "--detach")
    assert repo.check().returncode == 2
    repo.git("update-ref", "refs/remotes/origin/release/1.2.3", repo.sha)
    assert repo.check().returncode == 0
    repo.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "--allow-empty", "-qm", "next")
    assert repo.check().returncode == 2
