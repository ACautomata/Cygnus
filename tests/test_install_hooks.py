"""Exercise local Git configuration in a disposable clone."""

import os
import shutil
import subprocess
from pathlib import Path


class TestHookInstallation:
    def test_repeat_install_restores_executable_hooks(self, tmp_path: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        hooks = tmp_path / ".githooks"
        shutil.copytree(Path(__file__).resolve().parents[1] / ".githooks", hooks)
        for _ in range(2):
            for name in ("commit-msg", "pre-commit", "pre-push"):
                (hooks / name).chmod(0o644)
            subprocess.run(["bash", ".githooks/install.sh"], cwd=tmp_path, check=True)
            config = subprocess.check_output(
                ["git", "config", "--local", "core.hooksPath"], cwd=tmp_path, text=True
            )
            assert config.strip() == ".githooks"
            for name in ("commit-msg", "pre-commit", "pre-push"):
                assert os.access(hooks / name, os.X_OK)

    def test_missing_tomllib_blocks_install(self, tmp_path: Path) -> None:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        shutil.copytree(Path(__file__).resolve().parents[1] / ".githooks", tmp_path / ".githooks")
        python = tmp_path / "python3"
        python.write_text("#!/bin/sh\nexit 1\n")
        python.chmod(0o755)
        result = subprocess.run(
            ["bash", ".githooks/install.sh"],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        assert "Python 3.11+" in result.stderr
        assert subprocess.run(
            ["git", "config", "--local", "--get", "core.hooksPath"], cwd=tmp_path
        ).returncode == 1
