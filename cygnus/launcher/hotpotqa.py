"""Orchestrate the frozen async QA contract and its server-side processes."""

import os
import socket
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from yaml import YAMLError

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchContract,
    HotpotQaLaunchSettingsReader,
    HotpotQaLaunchEnvironment,
    HotpotQaRunLayout,
)
from cygnus.adapters.verl_config import GrpoRecipe
from cygnus.launcher.checkout import Checkout
from cygnus.launcher.hotpotqa_contract import HotpotQaShellContract
from cygnus.launcher.runtime import TrainingRuntime, ProcessRunner, Runner


class HotpotQaLauncher:
    def __init__(
        self,
        runner: Runner | None = None,
        spawn: Callable[..., subprocess.Popen] = subprocess.Popen,
    ):
        self.spawn = spawn
        self.runtime = TrainingRuntime(runner or ProcessRunner())

    def run(self, environ: Mapping[str, str]) -> int:
        try:
            return self.launch(dict(environ))
        except (ValueError, OSError, subprocess.CalledProcessError, YAMLError) as error:
            print(f"ERROR: HotPotQA {error}", file=sys.stderr)
            return 2

    def launch(self, env: dict[str, str]) -> int:
        mode = env.get("EXPERIMENT_MODE") or "full"
        if mode not in ("full", "smoke"):
            raise ValueError(f"EXPERIMENT_MODE must be full or smoke, got {mode!r}")
        env.update(HotpotQaShellContract().defaults(mode, env))
        for flag in ("PLAN_ONLY", "PRECHECK_ONLY"):
            if (env.get(flag) or "0") not in ("0", "1"):
                raise ValueError(f"{flag} must be 0 or 1")
        plan = env.get("PLAN_ONLY") == "1"
        repo = Path(__file__).resolve().parents[2]
        project = Path(env.get("PROJECT_ROOT") or repo.parent)
        sha, revision = Checkout(repo).source_revision()
        env.update(
            EXPERIMENT_MODE=mode,
            REPO_ROOT=str(repo),
            PROJECT_ROOT=str(project),
            CYGNUS_SOURCE_REVISION=revision,
        )
        defaults = dict(
            RUN_SHA=sha,
            INSTANCE_NAME=socket.gethostname(),
            PERSISTENT_ROOT="/input2",
            MODEL_PATH="/model",
            DATA_DIR="/data",
            RECIPE_PATH=repo / "configs/verl/hotpotqa-async.yaml",
            LAUNCHER_SCRIPT=Path(__file__).resolve(),
            VERL_DAS_ROOT=project / "src/third_party/verl-das",
            CYGNUS_PYTHON_PACKAGES=project / "python-packages",
            PYTHON_EXECUTABLE="/usr/bin/python3",
            CONFIDENCE_SOURCE="none",
            REWARD_DOMAIN="qa",
            REWARD_SHAPE="paper",
            REWARD_TAU="",
            DEFERRED_SCORING="1",
            HEALTH_ENABLED="0",
        )
        env["RUN_NAME"] = (
            env.get("RUN_NAME")
            or f"hotpotqa-{mode}-{datetime.now():%Y%m%d-%H%M%S}-{env.get('RUN_SHA') or sha}"
        )
        if not plan and mode == "full":
            gate = [
                env.get("HOTPOTQA_SMOKE_GATE_PYTHON") or "/usr/bin/python3",
                "-m",
                "cygnus.cli",
                "train",
                "smoke-gate",
                str(Path(env.get("PERSISTENT_ROOT") or "/input2") / "cygnus"),
                "--exclude-run",
                env["RUN_NAME"],
            ]
            if self.runtime.runner.run(
                gate,
                dict(
                    env,
                    HOTPOTQA_SOURCE_REVISION=sha,
                    PYTHONPATH=f"{repo}:{env.get('PYTHONPATH', '')}",
                ),
            ):
                raise ValueError(
                    "full requires an independent passing smoke at the current source revision"
                )
        for key, value in defaults.items():
            if not env.get(key):
                if not plan and key in ("MODEL_PATH", "DATA_DIR"):
                    raise ValueError(f"set {key} to the external mount")
                env[key] = str(value)
        for key in ("HEALTH_ENABLED", "DEFERRED_SCORING", "REWARD_TAU"):
            if env[key] != defaults[key]:
                raise ValueError(f"invalid {key}")
        settings = HotpotQaLaunchSettingsReader().read(env)
        for path in (settings.model_path, settings.data_dir, settings.persistent_root):
            self.runtime.check_path(path)
        contract = HotpotQaLaunchContract(settings)
        contract.validate(check_paths=not plan)
        recipe = contract.effective_recipe(GrpoRecipe.load(settings.recipe_path))
        layout = HotpotQaRunLayout(settings)
        frozen = HotpotQaLaunchEnvironment(settings, layout).values()
        overrides = contract.overrides(recipe, layout, frozen)
        if plan:
            print(
                f"PLAN experiment_mode={mode}",
                f"PLAN run_name={settings.run_name}",
                f"PLAN run_dir={layout.run_dir}",
                *overrides,
                sep="\n",
            )
            return 0
        return self.execute(env, layout, frozen, overrides)

    def execute(
        self,
        env: dict[str, str],
        layout: HotpotQaRunLayout,
        frozen: dict[str, str],
        overrides: list[str],
    ) -> int:
        self.runtime.dtk_path = env.get("DTK_ENV_PATH") or "/opt/dtk/env.sh"
        repo = Path(env["REPO_ROOT"])
        for source in ("deferred_sampling.py", "verl_reward.py"):
            if not os.access(repo / "cygnus/adapters" / source, os.R_OK):
                raise ValueError(f"source missing: {source}")
        inherited = env.get("PYTHONPATH")
        env.update(frozen)
        if inherited:
            env["PYTHONPATH"] += ":" + inherited
        env.pop("CYGNUS_REWARD_TAU", None)
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            HF_ENDPOINT=env.get("HF_ENDPOINT") or "https://hf-mirror.com",
            VLLM_CUDART_SO_PATH="/opt/dtk/hip/lib/libgalaxyhip.so",
            TRITON_HIP_CLANG_PATH="/opt/dtk/aillvm/bin/clang",
            TRITON_HIP_LLD_PATH="/opt/dtk/aillvm/bin/ld.lld",
            RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="0",
            OMP_NUM_THREADS="1",
            PYTORCH_ALLOC_CONF=env.get("PYTORCH_ALLOC_CONF")
            or "expandable_segments:True",
            TOKENIZERS_PARALLELISM="true",
            TRANSFORMERS_VERBOSITY="error",
        )
        if self.runtime.runner.run(self.command(env, "precheck-hotpotqa"), env):
            raise ValueError(
                "precheck failed; no run directory, Ray process, or training resource was created"
            )
        if env.get("PRECHECK_ONLY") == "1":
            print(
                "PRECHECK OK: complete HotPotQA recipe and read-only host checks passed"
            )
            return 0
        Checkout(repo).release()
        if self.runtime.runner.run(self.command(env, "prepare-hotpotqa"), env):
            raise ValueError(
                "cannot prepare or resume the frozen HotPotQA launch record"
            )
        for path in (
            *layout.required_directories(),
            layout.launch_record,
            layout.launch_env,
            layout.recipe_overrides,
            layout.launch_script,
            layout.frozen_manifest,
            layout.launch_history,
        ):
            if not path.exists():
                raise ValueError(f"prepared launch artifact is missing: {path}")
        if layout.recipe_overrides.read_text().splitlines() != overrides:
            raise ValueError("frozen recipe overrides do not match the launch contract")
        return self.train(env, layout, overrides)

    def command(self, env: dict[str, str], *args: str) -> list[str]:
        return self.runtime.dtk(
            [env["PYTHON_EXECUTABLE"], "-m", "cygnus.cli", "train", *args]
        )

    def train(
        self, env: dict[str, str], layout: HotpotQaRunLayout, overrides: list[str]
    ) -> int:
        run = layout.run_dir
        exit_file = run / "exit_code"
        exit_file.unlink(missing_ok=True)
        env.update(
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
            TENSORBOARD_DIR=str(run / "tensorboard"),
        )
        log = (
            run / "train.log"
            if (env.get("HOTPOTQA_LOG_TEE") or env.get("RUBRIC_LOG_TEE") or "1") == "1"
            else None
        )
        if log:
            env["HOTPOTQA_LOG_TEE"] = "0"
        sampler = None
        status = 1
        try:
            hy_log = run / "hy_smi.log"
            interval = env.get("HY_SMI_INTERVAL") or "10"
            try:
                with hy_log.open("a") as stream:
                    sampler = self.spawn(
                        self.command(
                            env,
                            "sample-devices",
                            "--log",
                            str(hy_log),
                            "--interval",
                            interval,
                            "--hy-smi",
                            env.get("HY_SMI_BINARY") or "hy-smi",
                        ),
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                    print(
                        f"DEVICE_SAMPLER pid={sampler.pid} log={hy_log} interval={interval}"
                    )
            except OSError as error:
                print(f"[device-sampler] {error}", file=sys.stderr)
            for key in ("RUN_NAME", "RUN_DIR", "CKPT_DIR", "DIAG_DIR", "EVIDENCE_DIR"):
                print(f"{'RUN' if key == 'RUN_NAME' else key} {env[key]}")
            training = dict(env, PYTHONPATH=env["REPO_ROOT"] + ":" + env["PYTHONPATH"])
            status = self.runtime.train(overrides, training, log)
            checkpoint = layout.ckpt_dir / f"global_step_{env['TOTAL_STEPS']}"
            if not status and not checkpoint.is_dir():
                print(
                    f"ERROR: final checkpoint was not saved at {checkpoint}",
                    file=sys.stderr,
                )
                status = 1
        finally:
            if sampler is not None:
                try:
                    sampler.terminate()
                    sampler.wait()
                except OSError as error:
                    print(f"[device-sampler] {error}", file=sys.stderr)
            if layout.launch_record.exists():
                try:
                    result = self.runtime.runner.run(
                        self.command(
                            env,
                            "finalize-hotpotqa",
                            str(run),
                            "--training-exit-code",
                            str(status),
                        ),
                        env,
                        log,
                    )
                except OSError as error:
                    print(error, file=sys.stderr)
                    result = 1
                if result:
                    print(
                        f"ERROR: HotPotQA summaries or report failed; diagnostics in {run}/postprocess.log and {run}/postprocess_status.json",
                        file=sys.stderr,
                    )
                    status = status or 1
            exit_file.write_text(f"{status}\n")
        return status
