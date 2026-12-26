"""Baseline training contracts at the CLI and process boundaries."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.cli import main
from cygnus.launcher.baseline import BaselineLauncher
from cygnus.launcher.checkout import Checkout
from cygnus.launcher.runtime import ProcessRunner, TrainingRuntime


@pytest.mark.parametrize("family", ["grpo", "rlcr"])
def test_paper_plan_ignores_ambient_bimodal_arm(family, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("PLAN_ONLY", "1")
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
    assert main(["train", family]) == 0
    assert capsys.readouterr().out == "PLAN reward_shape=paper\nPLAN reward_tau=\n"
    assert not list(tmp_path.iterdir())


def test_sequence_error_precedes_plan(monkeypatch, capsys):
    monkeypatch.setenv("PLAN_ONLY", "1")
    monkeypatch.setenv("TRAIN_BATCH", "3")
    monkeypatch.setenv("ROLLOUT_N", "5")
    assert main(["train", "grpo"]) == 1
    assert "TRAIN_BATCH * ROLLOUT_N = 15" in capsys.readouterr().err


def test_feature_launch_stops_before_creating_run_directories(tmp_path, monkeypatch):
    repo = tmp_path / "src"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "feature/demo"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-m",
            "base",
        ],
        cwd=repo,
        check=True,
    )
    shutil.copytree(Path(__file__).resolve().parents[2] / "cygnus", repo / "cygnus")
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("PRECHECK_ONLY", "1")
    result = subprocess.run(
        [sys.executable, "-m", "cygnus.cli", "train", "grpo"],
        cwd=repo,
        capture_output=True,
        text=True,
        env=dict(os.environ, REPO_ROOT=str(tmp_path)),
    )
    assert result.returncode == 2
    assert "feature/demo" in result.stderr
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "checkpoints").exists()


class RecordingRunner:
    def __init__(self, status=0):
        self.calls = []
        self.status = status

    def run(self, argv, env, log=None):
        self.calls.append((argv, env, log))
        if "verl.trainer.main_ppo" in argv:
            return self.status
        return 0


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setattr(Checkout, "release", lambda self: ("release/1.2.3", "abc123"))
    monkeypatch.setattr(Checkout, "check_verl", lambda self: None)
    (tmp_path / "model").mkdir()
    (tmp_path / "data").mkdir()
    for split in ("train", "test"):
        (tmp_path / "data" / f"{split}.parquet").touch()
    return dict(
        PROJECT_ROOT=str(tmp_path),
        MODEL_PATH=str(tmp_path / "model"),
        DATA_DIR=str(tmp_path / "data"),
        RUN_SHA="abc123",
        RUN_NAME="smoke",
        CYGNUS_REWARD_SHAPE="bimodal",
        CYGNUS_REWARD_TAU="0.3",
    )


def test_precheck_validates_recipe_without_starting_processes(deployment, tmp_path):
    runner = RecordingRunner()
    launcher = BaselineLauncher("rlcr", runner)
    env = dict(deployment, PRECHECK_ONLY="1")
    assert launcher.run(env) == 0
    assert launcher.run(dict(env, RECIPE_PATH=str(tmp_path / "bad"))) == 2
    assert launcher.run(dict(env, RUN_NAME="../escape")) == 2
    assert not runner.calls
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize(
    ("family", "source", "batch", "rollouts", "length"),
    [("grpo", "none", "8", "8", "5120"), ("rlcr", "rollout_tag", "2", "32", "1792")],
)
def test_real_launch_contract(
    family, source, batch, rollouts, length, deployment, tmp_path
):
    runner = RecordingRunner()
    assert BaselineLauncher(family, runner).run(deployment) == 0
    run = tmp_path / "runs/smoke"
    probe, stop, trainer, summary = runner.calls
    argv, env, log = trainer
    assert "device_count" in probe[0][-1]
    assert stop[0][-3:] == ["ray", "stop", "--force"]
    assert argv[:2] == ["bash", "-c"] and "source /opt/dtk/env.sh" in argv[2]
    assert "verl.trainer.main_ppo" in argv
    overrides = dict(arg.split("=", 1) for arg in argv if "=" in arg)
    assert overrides["data.train_batch_size"] == batch
    assert overrides["actor_rollout_ref.rollout.n"] == rollouts
    assert overrides["actor_rollout_ref.rollout.max_model_len"] == length
    assert overrides["reward.reward_manager.source"] == "importlib"
    assert overrides["reward.reward_manager.name"] == "VerlRewardManager"
    assert overrides["reward.reward_manager.module.path"].endswith(
        "/cygnus/adapters/verl_reward.py"
    )
    assert not any("agent_loop" in arg or "reward.num_workers" in arg for arg in argv)
    assert env["CYGNUS_CONFIDENCE_SOURCE"] == source
    assert env["CYGNUS_REWARD_SHAPE"] == "paper"
    assert "CYGNUS_REWARD_TAU" not in env
    assert env["VERL_USE_EXTERNAL_MODULES"] == "cygnus.verlplugin"
    assert log == run / "train.log"
    assert summary[0][-4:] == [
        "summarize",
        "reward-diagnostics",
        str(run / "reward_diagnostics"),
        str(run / "reward_summary.json"),
    ]
    assert (run / "exit_code").read_text() == "0\n"
    assert f"{family}.yaml" in (run / "env.txt").read_text()
    assert "algorithm.adv_estimator=grpo" in (run / "recipe_overrides.txt").read_text()


def test_frozen_launch_runs_from_run_directory_and_preserves_legacy_script(
    deployment, tmp_path
):
    runner = RecordingRunner(status=7)
    launcher = BaselineLauncher("rlcr", runner)
    assert launcher.run(deployment) == 7
    run = tmp_path / "runs/smoke"
    assert (run / "exit_code").read_text() == "7\n"
    assert len(runner.calls) == 3
    frozen = run / "launch.sh"
    assert os.access(frozen, os.X_OK)
    result = subprocess.run(
        [str(frozen)],
        cwd=run,
        capture_output=True,
        text=True,
        env=dict(
            os.environ, PLAN_ONLY="1", TRAIN_BATCH="1", ROLLOUT_N="1", PYTHONPATH=""
        ),
    )
    assert result.returncode == 0, result.stderr
    assert "PLAN reward_shape=paper" in result.stdout
    frozen.write_text("#!/bin/bash\nexit 3\n")
    assert launcher.run(deployment) == 7
    assert subprocess.run([str(frozen)]).returncode == 3


def test_external_mount_rejects_overlay(monkeypatch):
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: "/mnt/data overlay\n"
    )
    with pytest.raises(ValueError, match="dedicated external mount"):
        TrainingRuntime(RecordingRunner()).check_mount("/mnt/data/model")


def test_subprocess_runner_tees_both_streams(tmp_path, capsys):
    log = tmp_path / "train.log"
    status = ProcessRunner().run(
        ["bash", "-c", "echo out; echo err >&2; exit 5"], dict(os.environ), log
    )
    assert status == 5
    assert log.read_text() == capsys.readouterr().out == "out\nerr\n"


def test_rlcr_uses_tagged_dataset_and_records_resolved_settings(deployment, tmp_path):
    (tmp_path / "data").rename(tmp_path / "dataset")
    (tmp_path / "data/big-math-digits-tabc").mkdir(parents=True)
    for split in ("train", "test"):
        (tmp_path / "data/big-math-digits-tabc" / f"{split}.parquet").touch()
    del deployment["DATA_DIR"]
    runner = RecordingRunner()
    assert BaselineLauncher("rlcr", runner).run(deployment) == 0
    assert (
        f"data.train_files={tmp_path}/data/big-math-digits-tabc/train.parquet"
        in runner.calls[2][0]
    )
    run = tmp_path / "runs/smoke"
    assert "RUN_NAME=smoke" in (run / "launch_env.txt").read_text()
    assert "reward_shape=paper" in (run / "plan.txt").read_text()
