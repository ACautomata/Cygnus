"""The independent HotPotQA launcher contract and safety wiring."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from unittest.mock import Mock, patch

import pytest

from cygnus.launcher.hotpotqa import HotpotQaLauncher
from cygnus.cli.prepare_hotpotqa_run import HotpotQaPrepareCommand
from cygnus.launcher.checkout import Checkout

from cygnus.adapters.hotpotqa_resume import HotpotQaFrozenArtifactManifest
from cygnus.cli.launch_hotpotqa_async_cygnus import HotpotQaShellContract
from tests.adapters.test_hotpotqa_report import PersistentTestRoot, ReportRunFixture
import unittest
import tempfile
import contextlib
import io
import types

TRACED_SHELL_CONTRACT = "cygnus/cli/launch_hotpotqa_async_cygnus.py"

ROOT = Path(__file__).resolve().parents[2]


class LauncherInvocation:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.persistent_root = PersistentTestRoot("launcher-inputs")
        self.model = self.persistent_root.path / "model"
        self.data = self.persistent_root.path / "data"
        self.persistent = self.persistent_root.path / "persistent"
        self.packages = tmp_path / "python-packages"
        self.verl_das = tmp_path / "verl-das"
        for directory in (self.model, self.data, self.persistent, self.packages):
            directory.mkdir(parents=True, exist_ok=True)
        (self.data / "train.parquet").write_bytes(b"train")
        (self.data / "test.parquet").write_bytes(b"test")
        (self.verl_das / "third_party" / "verl" / "verl").mkdir(parents=True)

    def environment(self, **overrides: str) -> dict[str, str]:
        env = {
            **os.environ,
            "MODEL_PATH": str(self.model),
            "DATA_DIR": str(self.data),
            "PERSISTENT_ROOT": str(self.persistent),
            "CYGNUS_PYTHON_PACKAGES": str(self.packages),
            "VERL_DAS_ROOT": str(self.verl_das),
            "PRECHECK_ONLY": "1",
            "HOTPOTQA_LOG_TEE": "0",
            "HOTPOTQA_SMOKE_GATE_PYTHON": os.environ.get(
                "HOTPOTQA_TEST_PYTHON", sys.executable
            ),
        }
        env.update(overrides)
        return env

    def run(self, **overrides: str) -> subprocess.CompletedProcess:
        env = self.environment(**overrides)
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "hotpotqa-async"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )


class RecordedHost:
    def __init__(self, status, checkpoint, final):
        self.status = status
        self.checkpoint = checkpoint
        self.final = final
        self.calls = []
        self.sampler = Mock()

    def run(self, argv, env, log=None):
        self.calls.append(argv)
        if "precheck-hotpotqa" in argv:
            return 0
        if "prepare-hotpotqa" in argv:
            return HotpotQaPrepareCommand(env).run([])
        if "verl.trainer.main_ppo" in argv:
            self.sampler.assert_called_once()
            self.sampler.return_value.terminate.assert_not_called()
            assert "trainer.total_training_steps=4" in argv
            assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in argv
            assert env["CYGNUS_REWARD_DOMAIN"] == "qa"
            assert env["CYGNUS_CONFIDENCE_SOURCE"] == "none"
            assert env["CYGNUS_DEFERRED_SCORING"] == "1"
            assert env["CYGNUS_HEALTH_ENABLED"] == "0"
            assert env["VLLM_PLUGINS"] == ""
            assert "CYGNUS_REWARD_TAU" not in env
            assert (
                env["CYGNUS_REWARD_DIAGNOSTICS_DIR"]
                == env["RUN_DIR"] + "/reward_diagnostics_rollout"
            )
            if self.checkpoint:
                (Path(env["CKPT_DIR"]) / "global_step_4").mkdir()
            return self.status
        assert "finalize-hotpotqa" in argv
        self.sampler.return_value.terminate.assert_called_once()
        self.sampler.return_value.wait.assert_called_once()
        return self.final


class OutputCapture:
    def __init__(self):
        self._out = io.StringIO()
        self._err = io.StringIO()
        self._stack = contextlib.ExitStack()

    def start(self):
        self._stack.enter_context(contextlib.redirect_stdout(self._out))
        self._stack.enter_context(contextlib.redirect_stderr(self._err))

    def stop(self):
        self._stack.close()

    def readouterr(self):
        out = self._out.getvalue()
        err = self._err.getvalue()
        self._out.seek(0)
        self._out.truncate(0)
        self._err.seek(0)
        self._err.truncate(0)
        return types.SimpleNamespace(out=out, err=err)


class TestHotpotqaLauncher(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def setUp(self):
        self.capsys = OutputCapture()
        self.capsys.start()
        self.addCleanup(self.capsys.stop)

    def test_plan_without_a_host_or_smoke_record(self):
        for mode, steps in [("smoke", 4), ("full", 312)]:
            tmp_path = self._make_tmp_path()
            with self.subTest(mode=mode, steps=steps):
                result = LauncherInvocation(tmp_path).run(
                    EXPERIMENT_MODE=mode, PLAN_ONLY="1", PRECHECK_ONLY="0"
                )
                assert result.returncode == 0, result.stderr
                assert f"trainer.total_training_steps={steps}" in result.stdout
                assert "trainer.v1.trainer_mode=colocate_async" in result.stdout

    def test_full_launcher_rejects_every_downgrade_before_any_run_site_or_ray(self):
        for key, value in [
            ("EXPERIMENT_MODE", "debug"),
            ("TOTAL_STEPS", "311"),
            ("TOTAL_STEPS", "4"),
            ("TRAIN_BATCH", "32"),
            ("ROLLOUT_N", "16"),
            ("MINI_BATCH", "32"),
            ("MICRO_BATCH", "2"),
            ("MAX_PROMPT_LEN", "2048"),
            ("MAX_RESPONSE_LEN", "1024"),
            ("MAX_MODEL_LEN", "7167"),
            ("SAVE_FREQ", "10"),
            ("RESUME_MODE", "disable"),
            ("HEALTH_ENABLED", "1"),
            ("CONFIDENCE_SOURCE", "scoring_segment"),
            ("REWARD_DOMAIN", "math"),
            ("REWARD_SHAPE", "bimodal"),
            ("REWARD_TAU", "0.2"),
            ("DEFERRED_SCORING", "0"),
            ("SCORING_MAX_TOKENS", "256"),
            ("SCORING_REASK_MAX_TOKENS", "10"),
            ("SCORING_CONCURRENCY", "1"),
            ("REWARD_NUM_WORKERS", "1"),
            ("GPU_MEM_UTIL", "0.30"),
            ("TENSOR_PARALLEL", "2"),
            ("OPTIMIZER_OFFLOAD", "true"),
            ("FSDP_OFFLOAD_POLICY", "false"),
            ("PYTHON_EXECUTABLE", "/usr/local/bin/python3"),
            ("RUN_SHA", "badc0de"),
            ("RUN_NAME", "hotpotqa-smoke-20261216-abcdef1"),
            ]:
            tmp_path = self._make_tmp_path()
            with self.subTest(key=key, value=value):
                invocation = LauncherInvocation(tmp_path)

                result = invocation.run(PRECHECK_ONLY="1", **{key: value})

                assert result.returncode == 2
                assert not (
                    invocation.persistent / "cygnus" / "hotpotqa-full-20261216-abcdef1"
                ).exists()
                assert list(invocation.persistent.iterdir()) == []
                assert "ray stop" not in result.stdout

    def test_smoke_launcher_allows_only_scale_changes_and_no_auto_resume(self):
        for key, value in [
            ("TOTAL_STEPS", "8"),
            ("TOTAL_STEPS", "312"),
            ("TRAIN_BATCH", "64"),
            ("ROLLOUT_N", "16"),
            ("MINI_BATCH", "64"),
            ("SAVE_FREQ", "60"),
            ("RESUME_MODE", "auto"),
            ("REWARD_DOMAIN", "math"),
            ("CONFIDENCE_SOURCE", "scoring_segment"),
            ("DEFERRED_SCORING", "0"),
            ("REWARD_SHAPE", "bimodal"),
            ("HEALTH_ENABLED", "1"),
            ("MAX_RESPONSE_LEN", "768"),
            ("RUN_NAME", "hotpotqa-full-20261216-abcdef1"),
            ]:
            tmp_path = self._make_tmp_path()
            with self.subTest(key=key, value=value):
                invocation = LauncherInvocation(tmp_path)

                result = invocation.run(EXPERIMENT_MODE="smoke", **{key: value})

                assert result.returncode == 2
                assert "HotPotQA" in result.stderr
                assert not (invocation.persistent / "cygnus").exists()
                assert list(invocation.persistent.iterdir()) == []

    def test_full_launch_requires_independent_smoke_before_any_run_or_ray(self):
        tmp_path = self._make_tmp_path()
        invocation = LauncherInvocation(tmp_path)
        invocation.persistent.mkdir(parents=True, exist_ok=True)
        precheck = tmp_path / "precheck-stamp"
        python = tmp_path / "python"
        python.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"pathlib.Path({str(precheck)!r}).touch()\n"
            "print(sys.argv)\n",
            encoding="utf-8",
        )
        python.chmod(0o755)

        result = invocation.run(
            PYTHON_EXECUTABLE=str(python),
            PRECHECK_ONLY="1",
        )

        assert result.returncode == 2
        assert "smoke" in result.stderr.lower()
        assert not precheck.exists()
        assert not (invocation.persistent / "cygnus").exists()

    def test_full_launcher_uses_shared_contract_values_and_smoke_gate(self):
        tmp_path = self._make_tmp_path()
        assert HotpotQaShellContract().defaults("full")["TOTAL_STEPS"] == "312"
        assert HotpotQaShellContract().defaults("smoke")["TOTAL_STEPS"] == "4"
        assert HotpotQaShellContract().defaults("full")["MAX_MODEL_LEN"] == "7168"

    def test_valid_smoke_allows_full_to_reach_read_only_host_precheck(self):
        tmp_path = self._make_tmp_path()
        smoke = ReportRunFixture(tmp_path / "smoke", mode="smoke")
        smoke.complete(include_evaluation=False)
        source = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        record = smoke.layout.launch_record
        launch = json.loads(record.read_text(encoding="utf-8"))
        launch["source_revision"] = {"run_sha": source, "description": source}
        record.write_text(json.dumps(launch), encoding="utf-8")
        lines = []
        for line in smoke.layout.launch_env.read_text(encoding="utf-8").splitlines():
            key = line.split("=", 1)[0]
            if key in {"RUN_SHA", "CYGNUS_SOURCE_REVISION"}:
                line = f"{key}={source}"
            lines.append(line)
        smoke.layout.launch_env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        smoke.layout.frozen_manifest.unlink()
        HotpotQaFrozenArtifactManifest().write(smoke.run_dir)
        invocation = LauncherInvocation(tmp_path / "smoke" / "full")
        unused_persistent = invocation.persistent
        invocation.persistent = smoke.persistent
        shutil.rmtree(unused_persistent, ignore_errors=True)
        marker = tmp_path / "host-precheck-reached"
        dtk = tmp_path / "dtk-env.sh"
        dtk.write_text(f"touch {marker}\n", encoding="utf-8")

        result = invocation.run(
            PRECHECK_ONLY="1",
            DTK_ENV_PATH=str(dtk),
        )

        assert "SMOKE_GATE PASS" in result.stdout, result.stdout + result.stderr
        assert marker.exists(), result.stdout + result.stderr
        assert sorted(
            path.name for path in (invocation.persistent / "cygnus").iterdir()
        ) == [smoke.run_name]

    def test_read_only_precheck(self):
        tmp_path = self._make_tmp_path()
        launch = LauncherInvocation(tmp_path)
        host = RecordedHost(0, True, 0)
        assert HotpotQaLauncher(host).run(launch.environment(EXPERIMENT_MODE="smoke")) == 0
        assert len(host.calls) == 1 and "precheck-hotpotqa" in host.calls[0]
        assert not list(launch.persistent.iterdir())

    def test_training_and_finalization(self):
        for status, checkpoint, final, expected in [(0, True, 0, 0), (0, True, 1, 1), (0, False, 0, 1), (7, False, 1, 7)]:
            tmp_path = self._make_tmp_path()
            with self.subTest(status=status, checkpoint=checkpoint, final=final, expected=expected):
                launch = LauncherInvocation(tmp_path)
                host = RecordedHost(status, checkpoint, final)
                name = "hotpotqa-smoke-test"
                env = launch.environment(
                    EXPERIMENT_MODE="smoke",
                    RUN_NAME=name,
                    PRECHECK_ONLY="0",
                    CYGNUS_REWARD_TAU="0.2",
                )
                with patch.object(Checkout, "release", return_value=("release/1.0.0", "abc")):
                    assert HotpotQaLauncher(host, host.sampler).run(env) == expected
                run = launch.persistent / "cygnus" / name / "runs"
                assert (run / "exit_code").read_text().strip() == str(expected)
                assert host.calls[-1][-2:] == [
                    "--training-exit-code",
                    str(status or int(not checkpoint)),
                ]
                sampler = host.sampler.call_args.args[0]
                assert "sample-devices" in sampler and str(run / "hy_smi.log") in sampler
                assert sampler[-4:] == ["--interval", "10", "--hy-smi", "hy-smi"]
                resume = subprocess.run(
                    [str(run / "launch.sh")],
                    env=dict(os.environ, PLAN_ONLY="1", EXPERIMENT_MODE="full", RUN_NAME="wrong"),
                    cwd=tmp_path,
                    capture_output=True,
                    text=True,
                )
                assert resume.returncode == 0, resume.stderr
                assert (
                    f"PLAN run_name={name}" in resume.stdout
                    and "trainer.total_training_steps=4" in resume.stdout
                )

    def test_invalid_recipe_reports_validation_error(self):
        tmp_path = self._make_tmp_path()
        capsys = self.capsys
        recipe = tmp_path / "broken.yaml"
        recipe.write_text("algorithm: [")
        assert HotpotQaLauncher().run({"PLAN_ONLY": "1", "RECIPE_PATH": str(recipe)}) == 2
        error = capsys.readouterr().err
        assert "ERROR: HotPotQA" in error and "Traceback" not in error
