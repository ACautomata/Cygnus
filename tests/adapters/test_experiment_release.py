"""Exercise the server submission gate against real Git refs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import unittest
import tempfile


class ExperimentCheckout:
    def __init__(self, root):
        self.root = root
        self.git("init", "-q", "-b", "release/1.2.3")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "--allow-empty", "-qm", "base")
        self.sha = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def check(self):
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "check", "release"],
            cwd=self.root, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        )


class TestExperimentRelease(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_non_release_cannot_submit_even_at_same_commit(self):
        for branch in ["feature/demo", "develop", "main", "hotfix/1.2.3", "release/demo"]:
            with self.subTest(branch=branch):
                tmp_dir = tempfile.TemporaryDirectory()
                self.addCleanup(tmp_dir.cleanup)
                tmp_path = Path(tmp_dir.name)
                repo = ExperimentCheckout(tmp_path)
                repo.git("update-ref", "refs/remotes/origin/release/1.2.3", repo.sha)
                repo.git("switch", "-qc", branch)
                result = repo.check()
                assert result.returncode == 2
                assert branch in result.stderr

    def test_release_submission_identifies_exact_clean_source(self):
        tmp_path = self._tmp_path
        repo = ExperimentCheckout(tmp_path)
        result = repo.check()
        assert result.returncode == 0
        assert f"release/1.2.3 {repo.sha}" in result.stdout
        (tmp_path / "uncommitted.py").touch()
        assert repo.check().returncode == 2
        repo.git("add", "uncommitted.py")
        assert repo.check().returncode == 2

    def test_frozen_server_checkout_needs_exact_remote_release_tip(self):
        tmp_path = self._tmp_path
        repo = ExperimentCheckout(tmp_path)
        repo.git("switch", "-q", "--detach")
        assert repo.check().returncode == 2
        repo.git("update-ref", "refs/remotes/origin/release/1.2.3", repo.sha)
        assert repo.check().returncode == 0
        repo.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "--allow-empty", "-qm", "next")
        assert repo.check().returncode == 2
