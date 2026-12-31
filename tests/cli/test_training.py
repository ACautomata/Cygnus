"""Training utilities available without the training environment."""

import contextlib
import io
import unittest
import subprocess
from pathlib import Path

import pytest
import tomllib

from cygnus.cli import main


class TestTraining(unittest.TestCase):

    def test_training_help(self):
        for command, option in [
            ("recipe", "--require-full-math"),
            ("arm-symmetry", "record"),
            ("provenance", "--help"),
            ("precheck-hotpotqa", "--help"),
            ("smoke-gate", "--smoke-run-dir"),
            ("prepare-hotpotqa", "--help"),
            ("sample-devices", "--max-samples"),
            ("finalize-hotpotqa", "--training-exit-code"),
            ("export-checkpoint", "--verify-only"),
            ("hotpotqa-contract", "smoke"),
        ]:
            with self.subTest(command=command, option=option):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    with pytest.raises(SystemExit) as result:
                        main(["train", command, "--help"])
                assert result.value.code == 0
                assert option in out.getvalue()


class TestVerlCheckout:
    def test_requires_configured_root(self, monkeypatch, capsys):
        monkeypatch.delenv("VERL_DAS_ROOT", raising=False)
        assert main(["check", "verl"]) == 1
        assert "set VERL_DAS_ROOT" in capsys.readouterr().err

    def test_checks_both_trees_before_pin(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("VERL_DAS_ROOT", str(tmp_path))
        verl = tmp_path / "third_party/verl"
        verl.mkdir(parents=True)
        (tmp_path / ".gitignore").write_text("third_party/verl/\n")
        for root in (tmp_path, verl):
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "--allow-empty",
                    "-qm",
                    "base",
                ],
                cwd=root,
                check=True,
            )
            extra = root / "unexpected"
            extra.touch()
            assert main(["check", "verl"]) == 1
            assert (
                f"clean checkout for the Cygnus plugin: {root}\n?? unexpected"
                in capsys.readouterr().err
            )
            extra.unlink()
        assert main(["check", "verl"]) == 1
        assert "Expected pinned verl 88512193" in capsys.readouterr().err


class TestDeploymentTasks:
    def test_poe_dispatches_to_cli(self):
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        tasks = tomllib.loads(project.read_text())["tool"]["poe"]["tasks"]
        assert tasks["check-experiment-release"] == "python -m cygnus.cli check release"
        assert tasks["check-verl"] == "python -m cygnus.cli check verl"
        assert tasks["train-grpo"] == "python -m cygnus.cli train grpo"
        assert tasks["train-rlcr"] == "python -m cygnus.cli train rlcr"
        assert tasks["train-hotpotqa"] == "python -m cygnus.cli train hotpotqa-async"
        assert tasks["serve-eval-replicas"] == "python -m cygnus.cli eval serve-replicas"
