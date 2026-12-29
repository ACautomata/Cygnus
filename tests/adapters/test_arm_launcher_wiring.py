"""Arm validation before path checks."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import unittest
import tempfile


class LauncherRun:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path

    def env(self, **overrides: str) -> dict[str, str]:
        values = {
            "MODEL_PATH": str(self.tmp_path / "model"),
            "DATA_DIR": str(self.tmp_path / "data"),
            "HEALTH_SLICE_PATH": str(self.tmp_path / "health.jsonl"),
            "CKPT_ROOT": str(self.tmp_path / "checkpoints"),
        }
        values.update(overrides)
        return {**os.environ, **values, "RUBRIC_LOG_TEE": "0"}

    def __call__(self, **overrides: str):
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "rubric-rlcr"],
            env=self.env(**overrides),
            capture_output=True,
            text=True,
            check=False,
        )


class TestArmLauncherWiring(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def _fixture_launcher(self):
        tmp_path = self._tmp_path
        return LauncherRun(tmp_path)

    def test_an_unknown_arm_is_rejected_before_any_path_check(self):
        launcher = self._fixture_launcher()
        result = launcher(REWARD_ARM="c")

        assert result.returncode == 2
        assert "REWARD_ARM must be a or b" in result.stderr

    def test_a_tau_without_the_bimodal_arm_is_rejected(self):
        for arm in ["", "a"]:
            with self.subTest(arm=arm):
                launcher = self._fixture_launcher()
                result = launcher(REWARD_ARM=arm, REWARD_TAU="0.3")

                assert result.returncode == 2
                assert "REWARD_TAU" in result.stderr

    def test_an_arm_needs_the_shared_record_directory(self):
        launcher = self._fixture_launcher()
        result = launcher(REWARD_ARM="b", REWARD_TAU="0.2")

        assert result.returncode == 2
        assert "ARM_RECORD_DIR" in result.stderr

    def test_the_record_directory_without_an_arm_is_rejected(self):
        launcher = self._fixture_launcher()
        result = launcher(ARM_RECORD_DIR="/mnt/checkpoints/arm-records")

        assert result.returncode == 2
        assert "ARM_RECORD_DIR" in result.stderr
