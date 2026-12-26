"""Single-segment training with the paper reward."""

import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping

from yaml import YAMLError

from cygnus.adapters.verl_config import GrpoRecipe
from cygnus.launcher.checkout import Checkout
from cygnus.launcher.rubric_async import DeferredScoring
from cygnus.launcher.runtime import (
    DEVICE_INFO,
    ProcessRunner,
    Runner,
    SequenceError,
    TrainingRuntime,
)

DEVICE_PROBE = DEVICE_INFO + "raise SystemExit(torch.cuda.device_count() != 8)"


@dataclass
class BaselineLauncher:
    family: str
    runner: Runner = field(default_factory=ProcessRunner)

    deferred: DeferredScoring | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.family == "rubric-rlcr-async":
            self.deferred = DeferredScoring()

    @property
    def log_flag(self) -> str:
        return "RUBRIC_LOG_TEE" if self.deferred else f"{self.family.upper()}_LOG_TEE"

    @property
    def project(self) -> str:
        if self.deferred:
            return "cygnus-t12-rubric-rlcr-async"
        return "cygnus-t4-grpo" if self.family == "grpo" else "cygnus-t6-rlcr"

    def summaries(self, run: Path) -> list[list[str]]:
        summaries = [
            [
                "reward-diagnostics",
                str(run / "reward_diagnostics"),
                str(run / "reward_summary.json"),
            ]
        ]

        if self.deferred:
            summaries.extend(self.deferred.summaries(run))
        return summaries

    def settings(self, environ: Mapping[str, str]) -> dict[str, str]:
        root = Path(__file__).resolve().parents[2]
        project = Path(environ.get("PROJECT_ROOT") or root.parent).resolve()
        grpo = self.family == "grpo"
        defaults = {
            "CONFIDENCE_SOURCE": "none" if grpo else "rollout_tag",
            "TOTAL_STEPS": "12",
            "SAVE_FREQ": "10",
            "MICRO_BATCH": "2" if grpo else "1",
            "MAX_PROMPT_LEN": "1024",
            "MAX_RESPONSE_LEN": "4096" if grpo else "768",
            "GPU_MEM_UTIL": "0.40" if grpo else "0.35",
            "TENSOR_PARALLEL": "2" if grpo else "1",
            "OPTIMIZER_OFFLOAD": "false",
            "FSDP_OFFLOAD_POLICY": "false" if grpo else "true",
            "CKPT_ROOT": str(project / "checkpoints"),
            "TRAIN_BATCH": "8" if grpo else "2",
            "ROLLOUT_N": "8" if grpo else "32",
            "MODEL_PATH": str(project / "data/models/Qwen2.5-7B"),
            "DATA_DIR": str(
                project
                / "data"
                / ("big-math-digits" if grpo else "big-math-digits-tabc")
            ),
            "VERL_DAS_ROOT": str(project / "src/third_party/verl-das"),
            "RECIPE_PATH": str(root / f"configs/verl/{self.family}.yaml"),
        }
        values = {
            "REPO_ROOT": str(root),
            "PROJECT_ROOT": str(project),
            **{key: environ.get(key) or default for key, default in defaults.items()},
        }

        values["MINI_BATCH"] = environ.get("MINI_BATCH") or values["TRAIN_BATCH"]
        values["MAX_MODEL_LEN"] = environ.get("MAX_MODEL_LEN") or str(
            int(values["MAX_PROMPT_LEN"]) + int(values["MAX_RESPONSE_LEN"])
        )
        if self.deferred:
            self.deferred.configure(values, environ)
        return values

    def run(self, environ: Mapping[str, str]) -> int:
        try:
            values = self.settings(environ)
            runtime = TrainingRuntime(self.runner)
            count = runtime.check_sequences(values["TRAIN_BATCH"], values["ROLLOUT_N"])
            if environ.get("PLAN_ONLY") == "1":
                print("PLAN reward_shape=paper")
                print("PLAN reward_tau=")
                return 0
            _, revision = Checkout(Path(values["REPO_ROOT"])).release()
            Checkout(Path(values["VERL_DAS_ROOT"])).check_verl()
            recipe = GrpoRecipe.load(Path(values["RECIPE_PATH"])).overrides()
            if not Path(values["MODEL_PATH"]).is_dir():
                raise ValueError(f"missing model directory: {values['MODEL_PATH']}")
            for split in ("train", "test"):
                path = Path(values["DATA_DIR"]) / f"{split}.parquet"
                if not path.is_file():
                    raise ValueError(f"missing dataset: {path}")
            values["RUN_SHA"] = environ.get("RUN_SHA") or Checkout(
                Path(values["REPO_ROOT"])
            ).git("rev-parse", "--short", "HEAD")
            values["RUN_NAME"] = (
                environ.get("RUN_NAME")
                or f"{datetime.now():%Y%m%d-%H%M%S}-{values['RUN_SHA']}"
            )
            name = values["RUN_NAME"]
            if (
                Path(name).name != name
                or name in (".", "..")
                or any(c in name for c in "\r\n")
            ):
                raise ValueError("invalid RUN_NAME")
            if environ.get("PRECHECK_ONLY") == "1":
                print(f"PRECHECK OK {self.family} {revision}")
                return 0
            return self.execute(runtime, values, environ, recipe, count)
        except (ValueError, OSError, subprocess.CalledProcessError, YAMLError) as error:
            print(f"ERROR: {str(error).removeprefix('ERROR: ')}", file=sys.stderr)
            return 1 if isinstance(error, SequenceError) else 2

    def execute(
        self,
        runtime: TrainingRuntime,
        values: dict[str, str],
        environ: Mapping[str, str],
        recipe: list[str],
        count: int,
    ) -> int:
        name = values["RUN_NAME"]
        run = Path(values["PROJECT_ROOT"]) / "runs" / name
        ckpt = Path(values["CKPT_ROOT"]) / name
        diag = run / "reward_diagnostics"
        if self.deferred:
            values["CKPT_DIR"] = str(ckpt)
        record = run / "launch_env.txt"
        run.mkdir(parents=True, exist_ok=True)
        if record.exists():
            frozen = dict(
                line.split("=", 1) for line in record.read_text().splitlines()
            )
            if frozen.get("TRAINING_FAMILY") != self.family:
                raise ValueError(
                    "different or unknown training family; use a new RUN_NAME"
                )
            for key, value in values.items():
                if frozen.get(key) != value:
                    raise ValueError(f"frozen {key} differs; use a new RUN_NAME")
        else:
            if (run / "launch.sh").exists():
                raise ValueError(
                    "legacy launch.sh requires its original release; use a new RUN_NAME"
                )
            with record.open("x", encoding="utf-8") as stream:
                print(f"TRAINING_FAMILY={self.family}", file=stream)
                for key, value in values.items():
                    print(f"{key}={value}", file=stream)
        diag.mkdir(exist_ok=True)
        ckpt.mkdir(parents=True, exist_ok=True)
        status = 2
        try:
            runtime.freeze(run, self.family, values)
            (run / "plan.txt").write_text(
                "PLAN reward_shape=paper\nPLAN reward_tau=\n", encoding="utf-8"
            )
            env = self.environment(values, environ, run)
            if self.deferred:
                self.deferred.prepare(values, env, run)
            args = {
                **values,
                "RUN_DIR": str(run),
                "CKPT_DIR": str(ckpt),
                "ROLLOUT_DIAG_DIR": env["CYGNUS_REWARD_DIAGNOSTICS_DIR"],
                "DIAG_DIR": str(diag),
                "SEQUENCES_PER_STEP": str(count),
                "PYTHONPATH": env["PYTHONPATH"],
                "PYTORCH_ALLOC_CONF": env["PYTORCH_ALLOC_CONF"],
            }
            (run / "recipe_overrides.txt").write_text(
                "\n".join(recipe) + "\n", encoding="utf-8"
            )
            info = run / "env.txt"
            metadata = self.metadata(args)
            overrides = self.overrides(args)
            if self.deferred:
                metadata += self.deferred.metadata(args)
                overrides.extend(self.deferred.overrides(args))
            info.write_text(metadata, encoding="utf-8")
            if self.runner.run(
                runtime.dtk(["/usr/bin/python3", "-c", DEVICE_PROBE]), env, info
            ):
                raise ValueError("expected 8 visible devices")
            verl = Path(values["VERL_DAS_ROOT"])
            with info.open("a", encoding="utf-8") as stream:
                for checkout in (verl, verl / "third_party/verl"):
                    if checkout.exists():
                        print(
                            Checkout(checkout).git("log", "-1", "--oneline"),
                            file=stream,
                        )
            runtime.stop_ray(env)
            log = (
                run / "train.log"
                if (environ.get(self.log_flag) or "1") == "1"
                else None
            )
            keys = ["RUN_NAME", "RUN_DIR", "CKPT_DIR", "DIAG_DIR"]
            if "EVIDENCE_DIR" in args:
                keys.append("EVIDENCE_DIR")
            for key in keys:
                line = f"{'RUN' if key == 'RUN_NAME' else key} {args[key]}"
                print(line, flush=True)
                if log:
                    with log.open("a", encoding="utf-8") as stream:
                        print(line, file=stream)
            status = runtime.train(recipe + overrides, env, log)
            for summary in self.summaries(run):
                if status:
                    return status
                status = 2
                status = self.runner.run(
                    runtime.dtk(
                        ["/usr/bin/python3", "-m", "cygnus.cli", "summarize", *summary]
                    ),
                    env,
                    log,
                )
            return status
        finally:
            (run / "exit_code").write_text(f"{status}\n", encoding="utf-8")

    def environment(
        self, v: dict[str, str], environ: Mapping[str, str], run: Path
    ) -> dict[str, str]:
        verl = v["VERL_DAS_ROOT"]
        env = dict(environ)
        env.pop("CYGNUS_REWARD_TAU", None)
        env.update(
            VERL_USE_EXTERNAL_MODULES="cygnus.verlplugin",
            PYTHONPATH=":".join(
                filter(
                    None,
                    [
                        v["REPO_ROOT"],
                        verl,
                        f"{verl}/third_party/verl",
                        env.get("PYTHONPATH"),
                    ],
                )
            ),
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
            CYGNUS_CONFIDENCE_SOURCE=v["CONFIDENCE_SOURCE"],
            CYGNUS_REWARD_SHAPE="paper",
            CYGNUS_REWARD_DIAGNOSTICS_DIR=str(run / "reward_diagnostics"),
            VERL_FILE_LOGGER_PATH=str(run / "metrics.jsonl"),
            TENSORBOARD_DIR=str(run / "tensorboard"),
        )
        env[self.log_flag] = "0"
        return env

    def metadata(self, v: dict[str, str]) -> str:
        return f"""run_name={v["RUN_NAME"]}
run_sha={v["RUN_SHA"]}
date={datetime.now().astimezone().isoformat(timespec="seconds")}
model_path={v["MODEL_PATH"]}
data_dir={v["DATA_DIR"]}
recipe={v["RECIPE_PATH"]}
confidence_source={v["CONFIDENCE_SOURCE"]}
train_batch={v["TRAIN_BATCH"]} rollout_n={v["ROLLOUT_N"]} mini_batch={v["MINI_BATCH"]} micro_batch={v["MICRO_BATCH"]} sequences_per_step={v["SEQUENCES_PER_STEP"]}
max_prompt_len={v["MAX_PROMPT_LEN"]} max_response_len={v["MAX_RESPONSE_LEN"]} max_model_len={v["MAX_MODEL_LEN"]}
total_steps={v["TOTAL_STEPS"]} save_freq={v["SAVE_FREQ"]}
tensor_parallel={v["TENSOR_PARALLEL"]} gpu_mem_util={v["GPU_MEM_UTIL"]} optimizer_offload={v["OPTIMIZER_OFFLOAD"]} fsdp_offload_policy={v["FSDP_OFFLOAD_POLICY"]}
pytorch_alloc_conf={v["PYTORCH_ALLOC_CONF"]}
"""

    def overrides(self, v: dict[str, str]) -> list[str]:
        return [
            f"data.train_files={v['DATA_DIR']}/train.parquet",
            f"data.val_files={v['DATA_DIR']}/test.parquet",
            f"data.train_batch_size={v['TRAIN_BATCH']}",
            f"data.max_prompt_length={v['MAX_PROMPT_LEN']}",
            f"data.max_response_length={v['MAX_RESPONSE_LEN']}",
            "data.dataloader_num_workers=0",
            f"actor_rollout_ref.model.path={v['MODEL_PATH']}",
            "actor_rollout_ref.model.enable_gradient_checkpointing=True",
            "actor_rollout_ref.model.use_remove_padding=True",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={v['MINI_BATCH']}",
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
            "reward.reward_manager.source=importlib",
            "reward.reward_manager.name=VerlRewardManager",
            f"reward.reward_manager.module.path={v['REPO_ROOT']}/cygnus/adapters/verl_reward.py",
            "trainer.critic_warmup=0",
            "trainer.logger=[console,file]",
            f"trainer.project_name={self.project}",
            f"trainer.experiment_name={v['RUN_NAME']}",
            "trainer.nnodes=1",
            "trainer.n_gpus_per_node=8",
            "trainer.device=cuda",
            f"trainer.total_training_steps={v['TOTAL_STEPS']}",
            "trainer.val_before_train=False",
            "trainer.test_freq=-1",
            f"trainer.save_freq={v['SAVE_FREQ']}",
            "trainer.max_actor_ckpt_to_keep=2",
            "trainer.resume_mode=disable",
            f"trainer.default_local_dir={v['CKPT_DIR']}",
            "+ray_kwargs.ray_init.num_gpus=8",
            "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang",
            "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_LLD_PATH=/opt/dtk/aillvm/bin/ld.lld",
            "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so",
            f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_ALLOC_CONF={v['PYTORCH_ALLOC_CONF']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin",
            f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={v['PYTHONPATH']}",
            f"+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_CONFIDENCE_SOURCE={v['CONFIDENCE_SOURCE']}",
            f"+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DIAGNOSTICS_DIR={v['ROLLOUT_DIAG_DIR']}",
            f"hydra.run.dir={v['RUN_DIR']}/hydra",
        ]
