"""The arm-record precheck refuses the deployments it was added to catch.

The launcher records each arm's deployment in one shared ``ARM_RECORD_DIR``
before any cluster work. The record carries the shape and tau so a tau scan
cannot overwrite an earlier experiment's record, and a sibling that already
recorded a different deployment fails the launch instead of printing a note.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"
MODEL = "/mnt/models/qwen2.5-math-7b"
DATA = "/mnt/data/big-math-digits-tabc"


class RecordRun:
    def __call__(
        self,
        record_dir: Path,
        arm: str,
        shape: str,
        *,
        tau: str | None = None,
        model_path: str = MODEL,
    ):
        args = [
            sys.executable,
            "-m", "cygnus.cli", "train", "arm-symmetry",
            "record",
            "--arm",
            arm,
            "--recipe",
            str(RECIPE),
            "--model-path",
            model_path,
            "--data-dir",
            DATA,
            "--rollout-n",
            "32",
            "--record-dir",
            str(record_dir),
            "--reward-shape",
            shape,
        ]
        if tau is not None:
            args += ["--reward-tau", tau]
        return subprocess.run(
            args,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )


class TestArmRecordPrecheck(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_the_record_carries_the_shape_and_the_tau(self):
        tmp_path = self._make_tmp_path()
        result = RecordRun()(tmp_path, "b", "bimodal", tau="0.3")

        assert result.returncode == 0, result.stderr
        payload = json.loads(
            (tmp_path / "arm_deployment-b.json").read_text(encoding="utf-8")
        )
        assert payload["reward_shape"] == "bimodal"
        assert payload["reward_tau"] == 0.3

    def test_the_paper_arm_records_no_tau(self):
        tmp_path = self._make_tmp_path()
        result = RecordRun()(tmp_path, "a", "paper")

        assert result.returncode == 0, result.stderr
        payload = json.loads(
            (tmp_path / "arm_deployment-a.json").read_text(encoding="utf-8")
        )
        assert payload["reward_shape"] == "paper"
        assert payload["reward_tau"] is None

    def test_the_second_arm_compares_against_the_recorded_sibling(self):
        tmp_path = self._make_tmp_path()
        first = RecordRun()(tmp_path, "a", "paper")
        second = RecordRun()(tmp_path, "b", "bimodal", tau="0.2")

        assert first.returncode == 0, first.stderr
        assert second.returncode == 0, second.stderr
        assert "ARM SYMMETRY OK" in second.stdout
        assert "skipping cross-arm comparison" not in second.stdout

    def test_a_diverging_sibling_fails_the_precheck(self):
        tmp_path = self._make_tmp_path()
        first = RecordRun()(tmp_path, "a", "paper")
        second = RecordRun()(
            tmp_path, "b", "bimodal", tau="0.2", model_path="/mnt/models/other"
        )

        assert first.returncode == 0, first.stderr
        assert second.returncode != 0
        assert "model_path" in second.stderr

    def test_a_record_from_another_tau_is_never_overwritten(self):
        tmp_path = self._make_tmp_path()
        first = RecordRun()(tmp_path, "b", "bimodal", tau="0.2")
        second = RecordRun()(tmp_path, "b", "bimodal", tau="0.3")

        assert first.returncode == 0, first.stderr
        assert second.returncode != 0
        assert "ARM_RECORD_DIR" in second.stderr
        payload = json.loads(
            (tmp_path / "arm_deployment-b.json").read_text(encoding="utf-8")
        )
        assert payload["reward_tau"] == 0.2

    def test_a_resumed_launch_rewrites_the_same_record(self):
        tmp_path = self._make_tmp_path()
        first = RecordRun()(tmp_path, "b", "bimodal", tau="0.2")
        second = RecordRun()(tmp_path, "b", "bimodal", tau="0.2")

        assert first.returncode == 0, first.stderr
        assert second.returncode == 0, second.stderr

    def test_recording_a_shape_the_arm_does_not_run_fails(self):
        tmp_path = self._make_tmp_path()
        result = RecordRun()(tmp_path, "a", "bimodal", tau="0.2")

        assert result.returncode != 0
        assert "paper" in result.stderr
        assert not (tmp_path / "arm_deployment-a.json").exists()
