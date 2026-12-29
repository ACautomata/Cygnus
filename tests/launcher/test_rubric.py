"""Sync Math launcher behavior at deployment and training process boundaries."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import pytest

from cygnus.cli import main
from cygnus.launcher.checkout import Checkout
from cygnus.launcher.rubric import RubricLauncher
from cygnus.launcher.runtime import TrainingRuntime


class TrainingHost:
    def __init__(self, status=0):
        self.calls = []
        self.status = status

    def run(self, argv, env, log=None):
        self.calls.append((argv, env, log))
        if "report" in argv:
            return main(argv[argv.index("report") :])
        if "verl.trainer.main_ppo" in argv:
            return self.status
        return 0


class TestRubricLauncher(unittest.TestCase):
    def setUp(self) -> None:
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.setattr(Checkout, "source_revision", lambda self: ("abcdef", "abcdef"))
        monkeypatch.setattr(Checkout, "release", lambda self: ("release/1.2.3", "abcdef"))
        monkeypatch.setattr(Checkout, "check_verl", lambda self: None)
        monkeypatch.setattr(TrainingRuntime, "check_mount", lambda self, path: None)

    def _deployment(self) -> dict:
        tmp_dir = TemporaryDirectory(prefix="cygnus-test-rubric-", dir="/var/tmp")
        self.addCleanup(tmp_dir.cleanup)
        volume = Path(tmp_dir.name)
        for folder in (
            "model",
            "data",
            "ckpt",
            "python-packages",
            "src/third_party/verl-das/third_party/verl/verl",
        ):
            (volume / folder).mkdir(parents=True)
        for file in ("data/train.parquet", "data/test.parquet", "health"):
            (volume / file).touch()
        return dict(
            PROJECT_ROOT=str(volume),
            MODEL_PATH=str(volume / "model"),
            DATA_DIR=str(volume / "data"),
            CKPT_ROOT=str(volume / "ckpt"),
            HEALTH_SLICE_PATH=str(volume / "health"),
            RUN_NAME="trial",
            RUN_SHA="abcdef",
            CYGNUS_REWARD_SHAPE="bimodal",
            CYGNUS_REWARD_TAU="0.3",
            CYGNUS_SCORING_ARM="wrong",
        )

    def test_pilot_precheck_is_read_only(self):
        deployment = self._deployment()
        volume = Path(deployment["PROJECT_ROOT"])
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            host = TrainingHost()
            env = dict(
                deployment,
                PRECHECK_ONLY="1",
                EXPERIMENT_MODE="st-pilot",
                SCORING_ARM="rubric-rlcr-st",
            )
            assert RubricLauncher(host).run(env) == 0
            assert "PRECHECK PILOT: st_pilot=1 gradient_pilot=1" in _stdout.getvalue()
            assert not list((volume / "ckpt").iterdir())
            assert any(
                "import cygnus.adapters.scoring_training_loop" in argv[-1]
                for argv, _, _ in host.calls
            )
            assert all(
                "ray" not in argv and "verl.trainer.main_ppo" not in argv
                for argv, _, _ in host.calls
            )

    def test_training_and_report(self):
        for mode, arm, batch, steps, status in [
            ("full", "", "64", "234", 0),
            ("full", "rubric-rlcr-st", "128", "234", 7),
            ("st-pilot", "rubric-rlcr-st", "2", "1", 0),
        ]:
            with self.subTest(mode=mode, arm=arm, batch=batch, steps=steps, status=status):
                deployment = self._deployment()
                volume = Path(deployment["PROJECT_ROOT"])
                host = TrainingHost(status)
                env = dict(deployment, EXPERIMENT_MODE=mode, SCORING_ARM=arm)
                assert RubricLauncher(host).run(env) == status
                run = volume / "ckpt/cygnus/trial/runs"
                assert (run / "exit_code").read_text().strip() == str(status)
                assert (run / "report.json").is_file() and (run / "report.md").is_file()
                assert (run / "launch.sh").stat().st_mode & 0o100
                frozen = dict(
                    line.split("=", 1) for line in (run / "launch_env.txt").read_text().splitlines()
                )
                assert frozen["EXPERIMENT_MODE"] == mode
                assert frozen["SCORING_ARM"] == arm
                assert frozen["PPO_MINI_BATCH_SIZE"] == batch
                assert (
                    "run_time_overlong_args=max_resp_len=4096,buffer_len=0"
                    in (run / "env.txt").read_text()
                )
                argv, env, log = next(
                    call for call in host.calls if "verl.trainer.main_ppo" in call[0]
                )
                assert log == run / "train.log"
                assert "source /opt/dtk/env.sh" in argv[2]
                assert f"actor_rollout_ref.actor.ppo_mini_batch_size={batch}" in argv
                assert f"trainer.total_training_steps={steps}" in argv
                assert "actor_rollout_ref.rollout.max_model_len=10240" in argv
                assert "trainer.max_actor_ckpt_to_keep=1000" in argv
                assert "trainer.del_local_ckpt_after_load=False" in argv
                assert "reward.reward_manager.name=VerlRewardManager" in argv
                assert env["PYTHONPATH"].startswith(str(volume / "python-packages") + ":")
                assert env["CYGNUS_REWARD_SHAPE"] == "paper" and "CYGNUS_REWARD_TAU" not in env
                assert env["VLLM_PLUGINS"] == ""
                manager = (
                    "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"
                    if arm
                    else "cygnus.adapters.health.HealthAgentLoopManager"
                )
                assert (
                    f"+actor_rollout_ref.rollout.agent.agent_loop_manager_class={manager}" in argv
                )
                if arm:
                    assert env["CYGNUS_SEGMENT_LOSS_MODE"] == "joint_token_mean"
                    assert env["CYGNUS_SCORING_LOSS_WEIGHT"] == "1.0"
                    assert "segment_loss_mode=joint_token_mean" in (run / "env.txt").read_text()
                    for key in (
                        "SCORING_ARM",
                        "SCORING_PROMPT_HASH",
                        "SCORING_TEMPERATURE",
                        "SCORING_TOP_P",
                        "SCORING_LOSS_WEIGHT",
                        "RUBRIC_VERSION",
                        "SEGMENT_LOSS_MODE",
                        "ST_GRADIENT_PILOT",
                    ):
                        assert env["CYGNUS_" + key] == frozen[key]
                        assert (
                            f'+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_{key}="{frozen[key]}"'
                            in argv
                        )
                else:
                    assert "CYGNUS_SCORING_ARM" not in env
                    assert "CYGNUS_SEGMENT_LOSS_MODE" not in env
                assert host.calls[-1][0][-3:] == ["report", "rubric-rlcr", str(run)]
                assert [
                    call[0][call[0].index("summarize") + 1]
                    for call in host.calls
                    if "summarize" in call[0]
                ] == ([] if status else ["reward-diagnostics", "scoring-costs"])

    def test_refuse_incompatible_resume(self):
        for key in [
            "EXPERIMENT_MODE",
            "ST_PILOT",
            "REWARD_ARM",
            "REWARD_SHAPE",
            "REWARD_TAU",
            "ARM_RECORD_DIR",
            "SCORING_ARM",
            "AGENT_LOOP_MANAGER_CLASS",
            "PPO_MINI_BATCH_SIZE",
        ]:
            with self.subTest(key=key):
                deployment = self._deployment()
                volume = Path(deployment["PROJECT_ROOT"])
                _stdout, _stderr = StringIO(), StringIO()
                with redirect_stdout(_stdout), redirect_stderr(_stderr):
                    host = TrainingHost()
                    launcher = RubricLauncher(host)
                    assert launcher.run(deployment) == 0
                    run = volume / "ckpt/cygnus/trial/runs"
                    record = run / "launch_env.txt"
                    frozen = dict(line.split("=", 1) for line in record.read_text().splitlines())
                    frozen[key] = "incompatible"
                    record.write_text("".join(f"{k}={v}\n" for k, v in frozen.items()))
                    host.calls.clear()
                    assert launcher.run(deployment) == 2
                    assert f"frozen with {key}=" in _stderr.getvalue()
                    assert not any("verl.trainer.main_ppo" in call[0] for call in host.calls)
                    assert (run / "exit_code").read_text() == "2\n"

    def test_frozen_bimodal_cli_replays_its_plan_and_rejects_stale_cache(self):
        deployment = self._deployment()
        volume = Path(deployment["PROJECT_ROOT"])
        host = TrainingHost()
        env = dict(
            deployment,
            REWARD_ARM="b",
            REWARD_TAU="0.3",
            ARM_RECORD_DIR=str(volume / "ckpt/arms"),
        )
        assert RubricLauncher(host).run(env) == 0
        run = volume / "ckpt/cygnus/trial/runs"
        command = [str(run / "launch.sh")]
        options = dict(
            cwd=volume,
            env=dict(
                os.environ,
                PLAN_ONLY="1",
                REWARD_ARM="a",
                AGENT_LOOP_MANAGER_CLASS="wrong",
                REPO_ROOT="/bad",
                RUN_NAME="other",
            ),
            capture_output=True,
            text=True,
        )
        result = subprocess.run(command, **options)
        assert result.returncode == 0, result.stderr
        assert "arm=b shape=bimodal tau=0.3" in result.stdout
        cache = run / "recipe_overrides.txt"
        cache.write_text("wrong\n")
        result = subprocess.run(command, **options)
        assert result.returncode == 2 and "does not match this arm" in result.stderr
        assert cache.read_text() == "wrong\n"

    def test_health_scoring_budget_contract_defaults_to_2048(self):
        for mode, arm in [
            ("full", ""),
            ("full", "rubric-rlcr-st"),
            ("st-pilot", "rubric-rlcr-st"),
        ]:
            with self.subTest(mode=mode, arm=arm):
                deployment = self._deployment()
                volume = Path(deployment["PROJECT_ROOT"])
                host = TrainingHost(0)
                env = dict(deployment, EXPERIMENT_MODE=mode, SCORING_ARM=arm)
                with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                    assert RubricLauncher(host).run(env) == 0
                run = volume / "ckpt/cygnus/trial/runs"
                frozen = dict(
                    line.split("=", 1)
                    for line in (run / "launch_env.txt").read_text().splitlines()
                    if "=" in line
                )
                assert frozen["HEALTH_SCORING_MAX_TOKENS"] == "2048"
                launch_script = (run / "launch.sh").read_text()
                assert "export HEALTH_SCORING_MAX_TOKENS=2048" in launch_script
                env_summary = (run / "env.txt").read_text()
                assert "health_scoring_max_tokens=2048" in env_summary

    def test_plan_rejects_changes_to_fixed_contract_before_io(self):
        for key, value in [
            ("EXPERIMENT_MODE", "smoke"),
            ("TRAIN_BATCH", "2"),
            ("ROLLOUT_N", "8"),
            ("MINI_BATCH", "1"),
            ("MAX_PROMPT_LEN", "256"),
            ("MAX_MODEL_LEN", "4096"),
            ("MAX_RESPONSE_LEN", "2048"),
            ("HEALTH_INTERVAL", "1"),
            ("HEALTH_ENABLED", "0"),
            ("HEALTH_SLICE_SIZE", "8"),
            ("HEALTH_SCORING_MAX_TOKENS", "32"),
            ("HEALTH_SOLVE_MAX_TOKENS", "100"),
            ("HEALTH_ROLLOUTS_PER_QUESTION", "1"),
            ("HEALTH_SEED", "1"),
            ("HEALTH_TEMPERATURE", "1"),
            ("REWARD_NUM_WORKERS", "4"),
            ("HEALTH_REASK_MAX_TOKENS", "10"),
            ("CONFIDENCE_SOURCE", "none"),
            ("DEFAULT_AGENT_LOOP", "other"),
            ("SAVE_FREQ", "2"),
            ("RESUME_MODE", "disable"),
            ("OVERLONG_BUFFER_LEN", "128"),
            ("OPTIMIZER_OFFLOAD", "true"),
            ("FSDP_OFFLOAD_POLICY", "false"),
            ("PLAN_ONLY", "2"),
            ("PRECHECK_ONLY", "1"),
            ("RUN_NAME", "../outside"),
        ]:
            with self.subTest(key=key, value=value):
                deployment = self._deployment()
                volume = Path(deployment["PROJECT_ROOT"])
                settings = {**deployment, "PLAN_ONLY": "1", key: value}
                with patch.dict(os.environ, settings, clear=False):
                    assert main(["train", "rubric-rlcr"]) == 2
                    assert not list((volume / "ckpt").iterdir())

    def test_real_launch_refuses_dirty_source(self):
        deployment = self._deployment()
        volume = Path(deployment["PROJECT_ROOT"])
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            monkeypatch.setattr(
                Checkout, "source_revision", lambda self: ("abcdef", "abcdef-dirty")
            )
            host = TrainingHost()
            assert RubricLauncher(host).run(deployment) == 2
            assert "clean Git deployment" in _stderr.getvalue()
            assert not host.calls
            assert not list((volume / "ckpt").iterdir())

    def test_other_release_cannot_certify_loaded_launcher(self):
        deployment = self._deployment()
        volume = Path(deployment["PROJECT_ROOT"])
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            release = volume / "other-release"
            shutil.copytree(
                Path(__file__).resolve().parents[2] / "configs", release / "configs"
            )
            subprocess.run(
                ["git", "init", "-q", "-b", "release/1.2.3"], cwd=release, check=True
            )
            host = TrainingHost()
            assert RubricLauncher(host).run(dict(deployment, REPO_ROOT=str(release))) == 2
            assert "loaded launcher" in _stderr.getvalue()
            assert not host.calls
            assert not list((volume / "ckpt").iterdir())

    def test_ephemeral_model_path_is_rejected(self):
        deployment = self._deployment()
        _stdout, _stderr = StringIO(), StringIO()
        with redirect_stdout(_stdout), redirect_stderr(_stderr):
            host = TrainingHost()
            assert RubricLauncher(host).run(dict(deployment, MODEL_PATH="/tmp/model")) == 2
            assert "unsafe non-persistent path: /tmp/model" in _stderr.getvalue()
            assert not host.calls
