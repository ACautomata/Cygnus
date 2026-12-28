"""One arm's deployment record and the launch-time symmetry precheck.

The launcher persists each arm's deployment to the run directory so the second
arm can be compared against it, and ``cygnus train arm-symmetry`` exposes
the comparison as a standalone command. These tests drive the record value
object, the file adapter, and the script the way the launcher does.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

import pytest

from cygnus.adapters.verl_config import (
    ArmDeployment,
    ArmDeploymentFile,
    ArmDeploymentRecord,
)


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"


class ArmDeploymentFileScenario:
    def deployment(self, **overrides) -> ArmDeployment:
        values = dict(
            model_path="/mnt/models/qwen2.5-math-7b",
            data_dir="/mnt/data/big-math-digits-tabc",
            rollout_n=32,
            temperature=0.7,
            max_response_length=4096,
            total_training_steps=234,
            seed=43,
        )
        values.update(overrides)
        return ArmDeployment(**values)


scenario = ArmDeploymentFileScenario()


class ScriptRun:
    def __call__(self, *args: str):
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "arm-symmetry", *args],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )


class TestArmDeploymentFile(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_the_deployment_record_round_trips_through_json(self):
        tmp_path = self._tmp_path()
        record = ArmDeploymentRecord(arm="a", deployment=scenario.deployment())

        payload = record.as_json()
        restored = ArmDeploymentRecord.from_json(payload)

        assert restored == record
        assert payload["arm"] == "a"
        assert payload["deployment"]["rollout_n"] == 32

    def test_the_deployment_record_rejects_a_malformed_payload(self):
        with pytest.raises(ValueError):
            ArmDeploymentRecord.from_json({"arm": "a"})
        with pytest.raises(ValueError):
            ArmDeploymentRecord.from_json(
                {"arm": "a", "deployment": {"model_path": "/x"}}
            )

    def test_the_deployment_file_round_trips(self):
        tmp_path = self._tmp_path()
        path = tmp_path / "arm_deployment-b.json"
        record = ArmDeploymentRecord(arm="b", deployment=scenario.deployment(data_dir="/other"))

        ArmDeploymentFile().write(path, record)

        assert ArmDeploymentFile().read(path) == record
        assert json.loads(path.read_text(encoding="utf-8"))["arm"] == "b"

    def test_the_check_script_accepts_two_matching_deployment_files(self):
        tmp_path = self._tmp_path()
        file = ArmDeploymentFile()
        shared = scenario.deployment()
        path_a = tmp_path / "a.json"
        path_b = tmp_path / "b.json"
        file.write(path_a, ArmDeploymentRecord(arm="a", deployment=shared))
        file.write(path_b, ArmDeploymentRecord(arm="b", deployment=shared))

        result = ScriptRun()("check", str(path_a), str(path_b))

        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_the_check_script_names_the_diverging_item_and_fails(self):
        tmp_path = self._tmp_path()
        file = ArmDeploymentFile()
        path_a = tmp_path / "a.json"
        path_b = tmp_path / "b.json"
        file.write(path_a, ArmDeploymentRecord(arm="a", deployment=scenario.deployment()))
        file.write(
            path_b,
            ArmDeploymentRecord(arm="b", deployment=scenario.deployment(rollout_n=16)),
        )

        result = ScriptRun()("check", str(path_a), str(path_b))

        assert result.returncode != 0
        assert "rollout_n" in result.stderr
        assert "16" in result.stderr

    def test_the_check_script_accepts_a_run_directory_prefix(self):
        tmp_path = self._tmp_path()
        file = ArmDeploymentFile()
        shared = scenario.deployment()
        for arm in ("a", "b"):
            file.write(
                tmp_path / f"arm_deployment-{arm}.json",
                ArmDeploymentRecord(arm=arm, deployment=shared),
            )

        result = ScriptRun()("check", str(tmp_path))

        assert result.returncode == 0, result.stderr

    def test_record_mode_writes_the_arm_file_and_notes_the_missing_sibling(self):
        tmp_path = self._tmp_path()
        result = ScriptRun()(
            "record",
            "--arm",
            "b",
            "--recipe",
            str(RECIPE),
            "--model-path",
            "/mnt/models/qwen2.5-math-7b",
            "--data-dir",
            "/mnt/data/big-math-digits-tabc",
            "--rollout-n",
            "32",
            "--record-dir",
            str(tmp_path),
            "--reward-shape",
            "bimodal",
            "--reward-tau",
            "0.3",
        )

        assert result.returncode == 0, result.stderr
        saved = ArmDeploymentFile().read(tmp_path / "arm_deployment-b.json")
        assert saved.arm == "b"
        assert saved.deployment.rollout_n == 32
        assert saved.deployment.temperature == 0.7
        assert saved.reward_shape == "bimodal"
        assert saved.reward_tau == 0.3
        assert "skipping cross-arm comparison" in result.stdout

    def test_record_mode_rejects_a_rollout_n_that_differs_from_the_recipe(self):
        tmp_path = self._tmp_path()
        result = ScriptRun()(
            "record",
            "--arm",
            "a",
            "--recipe",
            str(RECIPE),
            "--model-path",
            "/mnt/models/qwen2.5-math-7b",
            "--data-dir",
            "/mnt/data/big-math-digits-tabc",
            "--rollout-n",
            "16",
            "--record-dir",
            str(tmp_path),
        )

        assert result.returncode != 0
        assert "rollout_n" in result.stderr
        assert not (tmp_path / "arm_deployment-a.json").exists()
