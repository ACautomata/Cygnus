"""Synchronous Math training and two-arm deployment plans."""

import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Mapping

from yaml import YAMLError

from cygnus.adapters.verl_config import (
    ArmRecipeRenderer,
    GrpoRecipe,
    PaperMathRecipe,
    TwoArmRecipes,
)
from cygnus.cli.check_arm_symmetry import ArmSymmetryCommand
from cygnus.launcher.checkout import Checkout
from cygnus.launcher.runtime import (
    ProcessRunner,
    Runner,
    SequenceError,
    TrainingRuntime,
)
from cygnus.reward.scoring_arm import ScoringTrainingConfig

PLATFORM_PROBE = """import importlib.metadata as md
from vllm.platforms import current_platform
from vllm.plugins import load_plugins_by_group

print(f"vllm_platform={type(current_platform).__module__}.{type(current_platform).__name__}")
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    entries = tuple(md.entry_points(group=group))
    for entry in entries:
        print(f"entry_point {group} {entry.name}={entry.value}")
    selected = load_plugins_by_group(group)
    print(f"selected_plugins {group}={sorted(selected)}")
    if selected:
        raise SystemExit(f"VLLM_PLUGINS must select no plugins; {group} selected {sorted(selected)}")
import os
print("PRECHECK PLATFORM: {}.{}; VLLM_PLUGINS={!r}".format(type(current_platform).__module__,type(current_platform).__name__,os.environ["VLLM_PLUGINS"]))
"""
DEVICE_INFO = """import importlib.metadata as md
import torch
print("torch", torch.__version__, "hip", torch.version.hip,
      "cuda_available", torch.cuda.is_available(),
      "device_count", torch.cuda.device_count())
for name in ("triton", "vllm", "vllm-hcu", "transformers", "ray", "numpy",
             "tensordict", "transferqueue", "math-verify", "flash-attn",
             "lightop", "deepgemm", "lmslim", "torchvision"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "ABSENT")
"""

SCORING_KEYS = "SCORING_ARM RUBRIC_VERSION SCORING_PROMPT_HASH SCORING_TEMPERATURE SCORING_TOP_P SCORING_LOSS_WEIGHT SEGMENT_LOSS_MODE".split()


@dataclass
class MathRecipe:
    values: dict[str, str]

    def render(self) -> list[str]:
        v = self.values
        recipe = GrpoRecipe.load(Path(v["RECIPE_PATH"]))
        PaperMathRecipe(recipe).validate()
        if not v["REWARD_ARM"]:
            return recipe.overrides()
        arm = TwoArmRecipes().arm(v["REWARD_ARM"])
        if v["REWARD_TAU"]:
            arm = replace(arm, reward_tau=float(v["REWARD_TAU"]))
        return ArmRecipeRenderer(recipe).overrides(arm)

    def deploy(self, lines: list[str]) -> list[str]:
        v = self.values
        arm = v["REWARD_ARM"]
        path = Path(v["RUN_DIR"]) / "recipe_overrides.txt"
        data = "".join(line + "\n" for line in lines)
        if path.is_file():
            if arm and data.encode() != path.read_bytes():
                raise ValueError(
                    f"{path} does not match this arm's render (REWARD_ARM={arm}); the run directory belongs to another arm or tau, use a new RUN_NAME"
                )
            lines = path.read_text().splitlines()
        else:
            path.write_text(data)
        if arm:
            Path(v["ARM_RECORD_DIR"]).mkdir(parents=True, exist_ok=True)
            args = [
                "record",
                "--arm",
                arm,
                "--recipe",
                v["RECIPE_PATH"],
                "--model-path",
                v["MODEL_PATH"],
                "--data-dir",
                v["DATA_DIR"],
                "--rollout-n",
                v["ROLLOUT_N"],
                "--record-dir",
                v["ARM_RECORD_DIR"],
                "--reward-shape",
                v["REWARD_SHAPE"],
            ]
            if arm == "b":
                args.extend(["--reward-tau", v["REWARD_TAU"]])
            if ArmSymmetryCommand().run(args):
                raise ValueError("arm deployment precheck failed; refusing to launch")
        return lines

    def plan(self) -> int:
        v = self.values
        run = Path(v["RUN_DIR"])
        run.mkdir(parents=True, exist_ok=True)
        self.deploy(self.render())
        arm = v["REWARD_ARM"]
        shape = v["REWARD_SHAPE"] or "paper"
        tau = v["REWARD_TAU"]
        record = Path(v["ARM_RECORD_DIR"]) / f"arm_deployment-{arm}.json" if arm else ""
        (run / "plan.txt").write_text(
            f"reward_arm={arm}\nreward_shape={shape}\nreward_tau={tau}\nrecipe_overrides={run}/recipe_overrides.txt\narm_record={record}\nrecord_dir={v['ARM_RECORD_DIR']}\nrun_dir={run}\n"
        )
        print(f"PLAN OK: arm={arm or 'single'} shape={shape} tau={tau}")
        return 0


@dataclass
class RubricLauncher:
    runner: Runner = field(default_factory=ProcessRunner)

    def run(self, environ: Mapping[str, str]) -> int:
        try:
            v = self.settings(environ)
            runtime = TrainingRuntime(self.runner)
            count = runtime.check_sequences(v["TRAIN_BATCH"], v["ROLLOUT_N"])
            root = Path(v["CKPT_ROOT"]).resolve()
            if (
                not Path(v["RUN_DIR"]).resolve().is_relative_to(root / "cygnus")
                or ".." in Path(v["RUN_NAME"]).parts
                or Path(v["RUN_NAME"]).is_absolute()
            ):
                raise ValueError("RUN_ROOT must be inside CKPT_ROOT")
            if v["ARM_RECORD_DIR"] and not Path(
                v["ARM_RECORD_DIR"]
            ).resolve().is_relative_to(root):
                raise ValueError(
                    "ARM_RECORD_DIR must be inside CKPT_ROOT so both arms keep their records on the persistent volume"
                )
            recipe = MathRecipe(v)
            if v["PLAN_ONLY"] == "1":
                return recipe.plan()
            env = self.environment(v, environ)
            lines = self.precheck(runtime, v, env, recipe)
            if v["PRECHECK_ONLY"] == "1":
                print(
                    f"PRECHECK OK: mode={v['EXPERIMENT_MODE']}, required Math recipe, external paths, volumes, source revisions and 8 GPUs"
                )
                print(
                    f"PRECHECK PILOT: st_pilot={v['ST_PILOT']} gradient_pilot={v['ST_GRADIENT_PILOT']}"
                )
                print(
                    "PRECHECK NOTE: GPU exclusivity must be confirmed by the run coordinator"
                )
                return 0
            Checkout(Path(v["REPO_ROOT"])).release()
            return self.launch(runtime, v, env, recipe, lines, count)
        except SequenceError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        except (OSError, ValueError, subprocess.CalledProcessError, YAMLError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2

    def settings(self, e: Mapping[str, str]) -> dict[str, str]:
        root = Path(e.get("REPO_ROOT") or Path(__file__).resolve().parents[2]).resolve()
        v = {
            key: e.get(key, "")
            for key in "MODEL_PATH DATA_DIR HEALTH_SLICE_PATH CKPT_ROOT REWARD_ARM REWARD_TAU ARM_RECORD_DIR SCORING_ARM OVERLONG_BUFFER_LEN".split()
        }
        for key in ("MODEL_PATH", "DATA_DIR", "HEALTH_SLICE_PATH", "CKPT_ROOT"):
            if not v[key]:
                raise ValueError(f"set {key} to the external mount")
        project = e.get("PROJECT_ROOT") or str(root.parent)
        pilot = e.get("EXPERIMENT_MODE") == "st-pilot"
        st = v["SCORING_ARM"] == "rubric-rlcr-st"
        manager = (
            "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"
            if st
            else "cygnus.adapters.health.HealthAgentLoopManager"
        )
        wiring = dict(
            AGENT_LOOP_CONFIG=str(
                root
                / "configs/verl"
                / (
                    "scoring_training_agent_loop.yaml"
                    if st
                    else "rubric_agent_loop.yaml"
                )
            ),
            DEFAULT_AGENT_LOOP="scoring_training_agent" if st else "rubric_agent",
            CONFIDENCE_SOURCE="scoring_segment",
            REWARD_NUM_WORKERS="1",
            OVERLONG_BUFFER_LEN="",
        )
        batch = "1" if pilot else "64"
        training = dict(
            TOTAL_STEPS="1" if pilot else "234",
            SAVE_FREQ="1" if pilot else "10",
            TRAIN_BATCH=batch,
            ROLLOUT_N="8" if pilot else "32",
            MINI_BATCH=batch,
            MAX_PROMPT_LEN="1024",
            MAX_RESPONSE_LEN="4096",
        )
        health = dict(
            HEALTH_INTERVAL="1" if pilot else "10",
            HEALTH_SLICE_SIZE="8" if pilot else "500",
            HEALTH_SCORING_MAX_TOKENS="512",
        )
        generation = dict(
            HEALTH_ROLLOUTS_PER_QUESTION="4", HEALTH_SOLVE_MAX_TOKENS="4096"
        )
        sampling = dict(
            HEALTH_REASK_MAX_TOKENS="20", HEALTH_SEED="43", HEALTH_TEMPERATURE="0.7"
        )
        memory = dict(GPU_MEM_UTIL="0.30", TENSOR_PARALLEL="1", MICRO_BATCH="1")
        offload = dict(OPTIMIZER_OFFLOAD="false", FSDP_OFFLOAD_POLICY="true")
        defaults = dict(
            **training,
            **health,
            **generation,
            **sampling,
            **memory,
            **offload,
            **wiring,
            AGENT_LOOP_MANAGER_CLASS=manager,
            RECIPE_PATH=str(
                root
                / "configs/verl"
                / ("rubric-rlcr-st.yaml" if st else "rubric-rlcr.yaml")
            ),
            EXPERIMENT_MODE="full",
            VERL_DAS_ROOT=f"{project}/src/third_party/verl-das",
            CYGNUS_PYTHON_PACKAGES=f"{project}/python-packages",
            GROUP_TIMEOUT_S="600",
            PLAN_ONLY="0",
            PRECHECK_ONLY="0",
            RESUME_MODE="disable" if pilot else "auto",
            MAX_MODEL_LEN="10240",
            HEALTH_ENABLED="1",
            HEALTH_CONCURRENCY="64",
        )
        v.update({key: e.get(key) or value for key, value in defaults.items()})
        try:
            sha = e.get("RUN_SHA") or Checkout(root).git("rev-parse", "--short", "HEAD")
        except subprocess.CalledProcessError:
            sha = "nogit"
        name = e.get("RUN_NAME") or f"rubric-rlcr-{datetime.now():%Y%m%d-%H%M%S}-{sha}"
        ckpt = Path(v["CKPT_ROOT"]) / "cygnus"
        run = ckpt / name / "runs"
        v.update(
            REPO_ROOT=str(root),
            PROJECT_ROOT=project,
            ST_PILOT=str(int(pilot)),
            ST_GRADIENT_PILOT=str(int(pilot)),
            REQUIRE_FULL_MATH="1",
            VLLM_PLUGINS="",
            RUN_SHA=sha,
            RUN_NAME=name,
            CYGNUS_CKPT_ROOT=str(ckpt),
            RUN_DIR=str(run),
            RUN_ROOT=str(run),
            CKPT_DIR=str(run.parent / "checkpoints"),
            DIAG_DIR=str(run / "reward_diagnostics"),
            HEALTH_OUTPUT_DIR=str(run),
            PPO_MINI_BATCH_SIZE=str(int(batch) * (2 if st else 1)),
        )
        arm = v["REWARD_ARM"]
        if v["EXPERIMENT_MODE"] not in ("full", "st-pilot"):
            raise ValueError("EXPERIMENT_MODE must be full or st-pilot")
        if pilot and not st:
            raise ValueError(
                "EXPERIMENT_MODE=st-pilot requires SCORING_ARM=rubric-rlcr-st"
            )
        if (
            e.get("CYGNUS_ST_GRADIENT_PILOT")
            and e["CYGNUS_ST_GRADIENT_PILOT"] != v["ST_PILOT"]
        ):
            raise ValueError(
                "st-pilot fixes CYGNUS_ST_GRADIENT_PILOT=1"
                if pilot
                else "full training rejects an ambient CYGNUS_ST_GRADIENT_PILOT; use a separate st-pilot run"
            )
        if pilot:
            if v["AGENT_LOOP_MANAGER_CLASS"] != manager:
                raise ValueError("st-pilot pins the dual-segment TQ manager")
            self.require(
                v,
                dict(**wiring, RESUME_MODE="disable"),
                "st-pilot fixes the ST method wiring and requires RESUME_MODE=disable",
            )
            if arm or e.get("CYGNUS_DEFERRED_SCORING") == "1":
                raise ValueError(
                    "st-pilot cannot combine the bimodal or deferred scoring paths"
                )
            self.require(
                v,
                training,
                "st-pilot performs exactly one shared actor update with TRAIN_BATCH=1 ROLLOUT_N=8 MINI_BATCH=1 and the fixed sequence budgets",
            )
            self.require(
                v,
                dict(**health, HEALTH_ENABLED="1", HEALTH_ROLLOUTS_PER_QUESTION="4"),
                "st-pilot fixes HEALTH_ENABLED=1, an eight-question smoke slice and its scoring budget",
            )
            self.require(
                v,
                dict(**memory, **offload),
                "st-pilot keeps the fixed FSDP2 memory and eight-DCU deployment",
            )
        else:
            self.require(
                v,
                dict(**training, **health),
                "the full Math recipe is fixed; the complete Math settings cannot be reduced",
            )
            if int(v["MAX_MODEL_LEN"]) < 10240 or any(
                v[k] != val for k, val in generation.items()
            ):
                raise ValueError(
                    "the full Math context and health generation budgets are fixed; the complete Math settings cannot be reduced"
                )
            method = "rubric-rlcr-st" if st else "rubric-rlcr"
            if v["AGENT_LOOP_MANAGER_CLASS"] != manager:
                raise ValueError(
                    f"{method} pins AGENT_LOOP_MANAGER_CLASS to {manager}, got '{v['AGENT_LOOP_MANAGER_CLASS']}'"
                )
            self.require(
                v,
                dict(**wiring, **sampling),
                f"the full {method} method wiring is fixed; the complete Math settings cannot be changed",
            )
            self.require(
                v,
                dict(HEALTH_ENABLED="1", RESUME_MODE="auto"),
                "the full Math experiment requires HEALTH_ENABLED=1 and RESUME_MODE=auto",
            )
            self.require(
                v,
                memory,
                "the complete Math memory contract fixes GPU_MEM_UTIL=0.30, TENSOR_PARALLEL=1 and MICRO_BATCH=1",
            )
            self.require(
                v,
                offload,
                "FSDP2 CPUOffloadPolicy is required; verl disables optimizer_offload when it is active",
            )
        for flag in ("PLAN_ONLY", "PRECHECK_ONLY"):
            if v[flag] not in ("0", "1"):
                raise ValueError(f"{flag} must be 0 or 1")
        if v["PLAN_ONLY"] == v["PRECHECK_ONLY"] == "1":
            raise ValueError("PLAN_ONLY and PRECHECK_ONLY are mutually exclusive")
        if arm not in ("", "a", "b"):
            raise ValueError(f"REWARD_ARM must be a or b, got '{arm}'")
        if v["REWARD_TAU"] and arm != "b":
            raise ValueError(
                "REWARD_TAU only applies to REWARD_ARM=b"
                if arm
                else "REWARD_TAU requires REWARD_ARM=b"
            )
        if arm and not v["ARM_RECORD_DIR"]:
            raise ValueError(
                "REWARD_ARM requires ARM_RECORD_DIR, a shared persistent directory for both arms' deployment records"
            )
        if not arm and v["ARM_RECORD_DIR"]:
            raise ValueError("ARM_RECORD_DIR only applies with REWARD_ARM=a or b")
        v["REWARD_SHAPE"] = TwoArmRecipes().arm(arm).reward_shape.value if arm else ""
        if arm == "b":
            v["REWARD_TAU"] = v["REWARD_TAU"] or str(TwoArmRecipes.DEFAULT_TAU)
        if v["SCORING_ARM"] and not st:
            raise ValueError(
                f"SCORING_ARM must be rubric-rlcr-st, got '{v['SCORING_ARM']}'"
            )
        if st:
            if not (root / "cygnus/cli/scoring_arm_provenance.py").is_file():
                raise ValueError(
                    f"REPO_ROOT does not contain the deployed scoring provenance: {root}"
                )
            if arm == "b":
                raise ValueError(
                    "rubric-rlcr-st cannot be combined with the bimodal reward shape (REWARD_ARM=b)"
                )
            if arm:
                raise ValueError(
                    "REWARD_ARM applies only to the existing rubric-rlcr arm; select rubric-rlcr-st with SCORING_ARM=rubric-rlcr-st"
                )
            if e.get("CYGNUS_DEFERRED_SCORING") not in (None, "", "0"):
                raise ValueError(
                    "rubric-rlcr-st requires synchronous scoring training; deferred scoring is not supported"
                )
            provenance = ScoringTrainingConfig(
                arm_name=v["SCORING_ARM"], confidence_source=v["CONFIDENCE_SOURCE"]
            ).provenance()
            v.update(
                RUBRIC_VERSION=provenance["rubric_version"],
                SCORING_PROMPT_HASH=provenance["prompt_hash"],
                SCORING_TEMPERATURE=str(provenance["scoring_temperature"]),
                SCORING_TOP_P=str(provenance["scoring_top_p"]),
                SCORING_LOSS_WEIGHT=str(provenance["scoring_loss_weight"]),
                SEGMENT_LOSS_MODE="joint_token_mean",
                SEGMENT_LOSS_INTEGRATION="pilot_validation_required",
            )
        return v

    def require(
        self, values: dict[str, str], expected: dict[str, str], message: str
    ) -> None:
        if any(values[key] != value for key, value in expected.items()):
            raise ValueError(message)

    def environment(self, v: dict[str, str], e: Mapping[str, str]) -> dict[str, str]:
        env = dict(e)
        for key in [*SCORING_KEYS, "SEGMENT_UPDATE_TELEMETRY_DIR", "REWARD_TAU"]:
            env.pop("CYGNUS_" + key, None)
        packages = [
            v["CYGNUS_PYTHON_PACKAGES"],
            v["REPO_ROOT"],
            v["VERL_DAS_ROOT"],
            v["VERL_DAS_ROOT"] + "/third_party/verl",
        ]
        if e.get("PYTHONPATH"):
            packages.append(e["PYTHONPATH"])
        env.update(
            VLLM_PLUGINS="",
            PYTHONDONTWRITEBYTECODE="1",
            VERL_USE_EXTERNAL_MODULES="cygnus.verlplugin",
            PYTHONPATH=os.pathsep.join(packages),
            CYGNUS_ST_GRADIENT_PILOT=v["ST_PILOT"],
        )
        return env

    def precheck(
        self,
        runtime: TrainingRuntime,
        v: dict[str, str],
        env: dict[str, str],
        recipe: MathRecipe,
    ) -> list[str]:
        volumes = ["MODEL_PATH", "DATA_DIR", "CKPT_ROOT", "HEALTH_SLICE_PATH"]
        for key in [*volumes, "RUN_DIR", "ARM_RECORD_DIR"]:
            if v[key]:
                runtime.check_path(v[key])
        if not os.access(v["MODEL_PATH"], os.R_OK):
            raise ValueError(f"model path is not readable: {v['MODEL_PATH']}")
        if not all(
            os.access(Path(v["DATA_DIR"]) / f"{split}.parquet", os.R_OK)
            for split in ("train", "test")
        ):
            raise ValueError(
                f"dataset parquet files are not readable under {v['DATA_DIR']}"
            )
        if not os.access(v["HEALTH_SLICE_PATH"], os.R_OK):
            raise ValueError(f"health slice is not readable: {v['HEALTH_SLICE_PATH']}")
        if not Path(v["CKPT_ROOT"]).is_dir() or not os.access(v["CKPT_ROOT"], os.W_OK):
            raise ValueError(
                f"CKPT_ROOT must be an existing writable external mount: {v['CKPT_ROOT']}"
            )
        for key in volumes:
            runtime.check_mount(v[key])
        if not all(
            os.access(v[key], os.R_OK) for key in ("RECIPE_PATH", "AGENT_LOOP_CONFIG")
        ):
            raise ValueError("recipe or agent-loop config is not readable")
        verl = Path(v["VERL_DAS_ROOT"])
        if not (verl / "third_party/verl/verl").is_dir():
            raise ValueError(f"pinned verl-das base is missing: {verl}")
        try:
            head, revision = Checkout(Path(v["REPO_ROOT"])).source_revision()
        except subprocess.CalledProcessError as error:
            raise ValueError(
                f"source deployment has no Git revision: {v['REPO_ROOT']}"
            ) from error
        if v["PRECHECK_ONLY"] != "1" and head != revision:
            raise ValueError(
                "real training requires a clean Git deployment at a fixed revision; commit and deploy the source before launching "
                + v["EXPERIMENT_MODE"]
            )
        if head != v["RUN_SHA"]:
            raise ValueError("RUN_SHA must match the deployed source revision")
        env["CYGNUS_SOURCE_REVISION"] = revision
        if self.runner.run(runtime.dtk(["true"]), env):
            raise ValueError("cannot source /opt/dtk/env.sh")
        if not Path(v["CYGNUS_PYTHON_PACKAGES"]).is_dir():
            raise ValueError(
                "verified project Python package directory is missing: "
                + v["CYGNUS_PYTHON_PACKAGES"]
            )
        try:
            Checkout(verl).check_verl()
        except (ValueError, subprocess.CalledProcessError) as error:
            raise ValueError(f"verl-das must be clean and pinned: {error}") from error
        imports = "import torch, vllm, ray, verl; import cygnus.adapters.verl_reward"
        if v["SCORING_ARM"]:
            imports += "; import cygnus.adapters.scoring_training_loop"
        if self.runner.run(runtime.dtk(["/usr/bin/python3", "-c", imports]), env):
            raise ValueError(
                "the frozen PYTHONPATH cannot import the training stack and selected Cygnus adapters"
            )
        if self.runner.run(
            runtime.dtk(
                [
                    "/usr/bin/python3",
                    "-c",
                    "import torch; raise SystemExit(torch.cuda.device_count() != 8)",
                ]
            ),
            env,
        ):
            raise ValueError("T10 requires all 8 GPUs")
        try:
            lines = recipe.render()
        except (ValueError, YAMLError) as error:
            raise ValueError(
                f"recipe does not match the complete Math contract: {error}"
            ) from error
        if self.runner.run(
            runtime.dtk(["/usr/bin/python3", "-c", PLATFORM_PROBE]), env
        ):
            raise ValueError(
                "cannot verify the built-in rollout platform and empty plugin selection"
            )
        return lines

    def training_env(self, v: dict[str, str], base: dict[str, str]) -> dict[str, str]:
        run = v["RUN_DIR"]
        env = dict(
            base,
            HF_ENDPOINT=base.get("HF_ENDPOINT") or "https://hf-mirror.com",
            VLLM_CUDART_SO_PATH="/opt/dtk/hip/lib/libgalaxyhip.so",
            TRITON_HIP_CLANG_PATH="/opt/dtk/aillvm/bin/clang",
            TRITON_HIP_LLD_PATH="/opt/dtk/aillvm/bin/ld.lld",
            RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="0",
            OMP_NUM_THREADS="1",
            PYTORCH_ALLOC_CONF=base.get("PYTORCH_ALLOC_CONF")
            or "expandable_segments:True",
            TOKENIZERS_PARALLELISM="true",
            TRANSFORMERS_VERBOSITY="error",
            CYGNUS_HEALTH_ATTEMPT_ID=f"{v['RUN_SHA']}-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}",
            CYGNUS_REWARD_DIAGNOSTICS_DIR=v["DIAG_DIR"],
            CYGNUS_REWARD_SHAPE=v["REWARD_SHAPE"] or "paper",
            VERL_FILE_LOGGER_PATH=f"{run}/metrics.jsonl",
            TENSORBOARD_DIR=f"{run}/tensorboard",
            RUBRIC_LOG_TEE="0",
        )
        keys = [
            "CONFIDENCE_SOURCE",
            "ROLLOUT_N",
            "GROUP_TIMEOUT_S",
            "RUN_NAME",
            *(key for key in v if key.startswith("HEALTH_")),
        ]
        if v["SCORING_ARM"]:
            keys.extend(SCORING_KEYS)
            env["CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR"] = v["DIAG_DIR"]
        if v["REWARD_TAU"]:
            keys.append("REWARD_TAU")
        env.update({"CYGNUS_" + key: v[key] for key in keys})
        return env

    def launch(
        self,
        runtime: TrainingRuntime,
        v: dict[str, str],
        base: dict[str, str],
        recipe: MathRecipe,
        lines: list[str],
        count: int,
    ) -> int:
        run = Path(v["RUN_DIR"])
        for key in ("RUN_DIR", "CKPT_DIR", "DIAG_DIR"):
            Path(v[key]).mkdir(parents=True, exist_ok=True)
        env = self.training_env(v, base)
        log = run / "train.log" if (base.get("RUBRIC_LOG_TEE") or "1") == "1" else None
        cli = ["/usr/bin/python3", "-m", "cygnus.cli"]
        status = 2
        (run / "exit_code").unlink(missing_ok=True)
        try:
            self.freeze(runtime, run, v)
            self.describe(runtime, run, v, env, count)
            lines = recipe.deploy(lines)
            runtime.stop_ray(env)
            for key in ("RUN_NAME", "RUN_DIR", "CKPT_DIR", "DIAG_DIR"):
                print("RUN" if key == "RUN_NAME" else key, v[key])
            status = runtime.train(lines + self.overrides(v, env), env, log)
            summary = str(run / "reward_summary.json")
            if not status:
                status = self.runner.run(
                    runtime.dtk(
                        [
                            *cli,
                            "summarize",
                            "reward-diagnostics",
                            v["DIAG_DIR"],
                            summary,
                        ]
                    ),
                    env,
                    log,
                )
            if not status:
                status = self.runner.run(
                    runtime.dtk(
                        [
                            *cli,
                            "summarize",
                            "scoring-costs",
                            summary,
                            env["VERL_FILE_LOGGER_PATH"],
                            str(run / "scoring_costs.json"),
                        ]
                    ),
                    env,
                    log,
                )
            health = run / "health_summary.json"
            if not status and health.is_file():
                print("HEALTH_SUMMARY", health)
                print(health.read_text())
            return status
        finally:
            (run / "exit_code").write_text(f"{status}\n")
            if (run / "launch_env.txt").is_file():
                try:
                    self.runner.run(
                        runtime.dtk([*cli, "report", "rubric-rlcr", str(run)]),
                        dict(env, PYTHONPATH=v["REPO_ROOT"]),
                        log,
                    )
                except OSError as error:
                    print(f"report failed: {error}", file=sys.stderr)

    def freeze(self, runtime: TrainingRuntime, run: Path, v: dict[str, str]) -> None:
        path = run / "launch_env.txt"
        if path.exists():
            frozen = {}
            for line in path.read_text().splitlines():
                key, _, value = line.partition("=")
                frozen.setdefault(key, value)
            optional = ("AGENT_LOOP_MANAGER_CLASS", "PPO_MINI_BATCH_SIZE")
            for key in (
                "EXPERIMENT_MODE",
                "ST_PILOT",
                "REWARD_ARM",
                "REWARD_SHAPE",
                "REWARD_TAU",
                "ARM_RECORD_DIR",
                "SCORING_ARM",
                *optional,
            ):
                value = frozen.get(key, "")
                if not value and key in optional:
                    continue
                if value != v[key]:
                    raise ValueError(
                        f"this run directory was frozen with {key}='{value}' but this launch sets '{v[key]}'; use a new RUN_NAME for another experiment mode, arm or tau"
                    )
        else:
            path.write_text(
                "".join(
                    f"{key}={value}\n"
                    for key, value in v.items()
                    if key not in ("PLAN_ONLY", "REPO_ROOT")
                )
            )
        runtime.freeze(
            run,
            "rubric-rlcr",
            {
                key: value
                for key, value in v.items()
                if key not in ("PLAN_ONLY", "PRECHECK_ONLY")
            },
        )

    def describe(
        self,
        runtime: TrainingRuntime,
        run: Path,
        v: dict[str, str],
        env: dict[str, str],
        count: int,
    ) -> None:
        path = run / "env.txt"
        if path.exists():
            return
        values = dict(
            v,
            DATE=datetime.now().astimezone().isoformat(timespec="seconds"),
            PYTORCH_ALLOC_CONF=env["PYTORCH_ALLOC_CONF"],
            SEQUENCES_PER_STEP=str(count),
        )
        lines = [
            "run_name={RUN_NAME}",
            "run_sha={RUN_SHA}",
            "experiment_mode={EXPERIMENT_MODE} st_pilot={ST_PILOT} gradient_pilot={ST_GRADIENT_PILOT}",
            "date={DATE}",
            "model_path={MODEL_PATH}",
            "data_dir={DATA_DIR}",
            "recipe={RECIPE_PATH}",
            "python_packages={CYGNUS_PYTHON_PACKAGES}",
            "agent_loop_config={AGENT_LOOP_CONFIG}",
            "default_agent_loop={DEFAULT_AGENT_LOOP}",
            "confidence_source={CONFIDENCE_SOURCE} reward_num_workers={REWARD_NUM_WORKERS} group_timeout_s={GROUP_TIMEOUT_S}",
            "reward_arm={REWARD_ARM} reward_shape={CYGNUS_REWARD_SHAPE} reward_tau={REWARD_TAU}",
            "scoring_arm={SCORING_ARM} rubric_version={RUBRIC_VERSION} scoring_prompt_hash={SCORING_PROMPT_HASH} scoring_temperature={SCORING_TEMPERATURE} scoring_top_p={SCORING_TOP_P} scoring_loss_weight={SCORING_LOSS_WEIGHT} segment_loss_mode={SEGMENT_LOSS_MODE} segment_loss_integration=pilot_validation_required agent_loop_manager={AGENT_LOOP_MANAGER_CLASS} ppo_mini_batch_size={PPO_MINI_BATCH_SIZE}",
            "health_enabled={HEALTH_ENABLED} health_interval={HEALTH_INTERVAL} health_slice_size={HEALTH_SLICE_SIZE} health_k={HEALTH_ROLLOUTS_PER_QUESTION} health_concurrency={HEALTH_CONCURRENCY}",
            "health_slice={HEALTH_SLICE_PATH} health_output={HEALTH_OUTPUT_DIR}",
            "health_solve_max_tokens={HEALTH_SOLVE_MAX_TOKENS} health_scoring_max_tokens={HEALTH_SCORING_MAX_TOKENS} health_reask_max_tokens={HEALTH_REASK_MAX_TOKENS} health_seed={HEALTH_SEED} health_temperature={HEALTH_TEMPERATURE}",
            "train_batch={TRAIN_BATCH} rollout_n={ROLLOUT_N} mini_batch={MINI_BATCH} micro_batch={MICRO_BATCH} sequences_per_step={SEQUENCES_PER_STEP}",
            "max_prompt_len={MAX_PROMPT_LEN} max_response_len={MAX_RESPONSE_LEN} max_model_len={MAX_MODEL_LEN}",
            "total_steps={TOTAL_STEPS} save_freq={SAVE_FREQ}",
            "tensor_parallel={TENSOR_PARALLEL} gpu_mem_util={GPU_MEM_UTIL} optimizer_offload={OPTIMIZER_OFFLOAD} fsdp_offload_policy={FSDP_OFFLOAD_POLICY}",
            "pytorch_alloc_conf={PYTORCH_ALLOC_CONF}",
            "vllm_plugins={VLLM_PLUGINS}",
            "run_time_overlong_args=max_resp_len={MAX_RESPONSE_LEN},buffer_len=0",
        ]
        values["CYGNUS_REWARD_SHAPE"] = env["CYGNUS_REWARD_SHAPE"]
        path.write_text(
            "".join(
                line.format_map(values) + "\n"
                for line in lines
                if v["SCORING_ARM"] or not line.startswith("scoring_arm=")
            )
        )
        self.runner.run(runtime.dtk(["/usr/bin/python3", "-c", DEVICE_INFO]), env, path)
        for root in (v["VERL_DAS_ROOT"], v["VERL_DAS_ROOT"] + "/third_party/verl"):
            self.runner.run(["git", "-C", root, "log", "-1", "--oneline"], env, path)

    def overrides(self, v: dict[str, str], env: dict[str, str]) -> list[str]:
        args = []
        prefix = "+ray_kwargs.ray_init.runtime_env.env_vars."
        if v["SCORING_ARM"]:
            for key in [
                *SCORING_KEYS,
                "SEGMENT_UPDATE_TELEMETRY_DIR",
                "ST_GRADIENT_PILOT",
            ]:
                args.append(f'{prefix}CYGNUS_{key}="{env["CYGNUS_" + key]}"')
        args.extend(
            [
                f"data.train_files={v['DATA_DIR']}/train.parquet",
                f"data.val_files={v['DATA_DIR']}/test.parquet",
                f"data.train_batch_size={v['TRAIN_BATCH']}",
                f"data.max_prompt_length={v['MAX_PROMPT_LEN']}",
                f"data.max_response_length={v['MAX_RESPONSE_LEN']}",
                "data.dataloader_num_workers=0",
                f"actor_rollout_ref.model.path={v['MODEL_PATH']}",
                "actor_rollout_ref.model.enable_gradient_checkpointing=True",
                "actor_rollout_ref.model.use_remove_padding=True",
                f"actor_rollout_ref.actor.ppo_mini_batch_size={v['PPO_MINI_BATCH_SIZE']}",
                f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={v['MICRO_BATCH']}",
                "actor_rollout_ref.actor.use_dynamic_bsz=false",
                "actor_rollout_ref.actor.fsdp_config.param_offload=false",
                f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={v['OPTIMIZER_OFFLOAD']}",
                f"actor_rollout_ref.actor.fsdp_config.offload_policy={v['FSDP_OFFLOAD_POLICY']}",
                "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.rollout.name=vllm",
                f"actor_rollout_ref.rollout.n={v['ROLLOUT_N']}",
                f"actor_rollout_ref.rollout.max_model_len={v['MAX_MODEL_LEN']}",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
                f"actor_rollout_ref.rollout.tensor_model_parallel_size={v['TENSOR_PARALLEL']}",
                f"actor_rollout_ref.rollout.gpu_memory_utilization={v['GPU_MEM_UTIL']}",
                "actor_rollout_ref.rollout.free_cache_engine=false",
                "actor_rollout_ref.rollout.enforce_eager=True",
                f"actor_rollout_ref.rollout.agent.default_agent_loop={v['DEFAULT_AGENT_LOOP']}",
                f"actor_rollout_ref.rollout.agent.agent_loop_config_path={v['AGENT_LOOP_CONFIG']}",
                f"+actor_rollout_ref.rollout.agent.agent_loop_manager_class={v['AGENT_LOOP_MANAGER_CLASS']}",
                f"reward.num_workers={v['REWARD_NUM_WORKERS']}",
                "reward.reward_manager.source=importlib",
                "reward.reward_manager.name=VerlRewardManager",
                f"reward.reward_manager.module.path={v['REPO_ROOT']}/cygnus/adapters/verl_reward.py",
                "trainer.critic_warmup=0",
                "trainer.logger=[console,file]",
                "trainer.project_name=cygnus-rubric-rlcr",
                f"trainer.experiment_name={v['RUN_NAME']}",
                "trainer.nnodes=1",
                "trainer.n_gpus_per_node=8",
                "trainer.device=cuda",
                f"trainer.total_training_steps={v['TOTAL_STEPS']}",
                "trainer.val_before_train=False",
                "trainer.test_freq=-1",
                f"trainer.save_freq={v['SAVE_FREQ']}",
                "trainer.max_actor_ckpt_to_keep=1000",
                f"trainer.resume_mode={v['RESUME_MODE']}",
                "trainer.del_local_ckpt_after_load=False",
                f"trainer.default_local_dir={v['CKPT_DIR']}",
                "+ray_kwargs.ray_init.num_gpus=8",
            ]
        )
        for key in [
            "TRITON_HIP_CLANG_PATH",
            "TRITON_HIP_LLD_PATH",
            "VLLM_CUDART_SO_PATH",
            "PYTORCH_ALLOC_CONF",
            "VERL_USE_EXTERNAL_MODULES",
            "PYTHONPATH",
            "CYGNUS_CONFIDENCE_SOURCE",
            "CYGNUS_REWARD_DIAGNOSTICS_DIR",
            "CYGNUS_SOURCE_REVISION",
            "CYGNUS_HEALTH_ATTEMPT_ID",
            "CYGNUS_HEALTH_SLICE_PATH",
            "CYGNUS_HEALTH_OUTPUT_DIR",
        ]:
            args.append(f"{prefix}{key}={env[key]}")
        for key in [
            "VLLM_PLUGINS",
            "CYGNUS_ROLLOUT_N",
            "CYGNUS_GROUP_TIMEOUT_S",
            "CYGNUS_RUN_NAME",
            "CYGNUS_HEALTH_ENABLED",
            "CYGNUS_HEALTH_INTERVAL",
            "CYGNUS_HEALTH_SLICE_SIZE",
            "CYGNUS_HEALTH_ROLLOUTS_PER_QUESTION",
            "CYGNUS_HEALTH_CONCURRENCY",
            "CYGNUS_HEALTH_SOLVE_MAX_TOKENS",
            "CYGNUS_HEALTH_SCORING_MAX_TOKENS",
            "CYGNUS_HEALTH_REASK_MAX_TOKENS",
            "CYGNUS_HEALTH_SEED",
            "CYGNUS_HEALTH_TEMPERATURE",
        ]:
            args.append(f'{prefix}{key}="{env[key]}"')
        args.append(f"hydra.run.dir={v['RUN_DIR']}/hydra")
        return args
