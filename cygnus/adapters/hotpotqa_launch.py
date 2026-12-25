"""HotPotQA-Modified launch contract, persistent layout, and frozen records.

The HotPotQA launcher runs one fixed asynchronous recipe in two declared modes:
``full`` (312 optimizer steps, 64 prompts x 32 rollouts) and ``smoke`` (4 steps,
2 prompts x 32 rollouts). Everything else in the recipe is shared and cannot be
changed through environment variables. This module owns the pure launch
contract and the write-once frozen launch record. Filesystem probes that need
the training host live in ``HotpotQaPrecheck`` and are injectable so local tests
never touch a real persistent mount.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cygnus.adapters.hotpot_qa_data import (
    HotpotQaInputContract,
    ParquetRowReader,
    ParquetRowReaderPort,
)
from cygnus.hotpotqa.model import (
    HotpotQaExperimentContract,
    HotpotQaLaunchPolicy,
)
from cygnus.adapters.hotpotqa_resume import (
    HotpotQaCheckpointRecovery,
    HotpotQaCheckpointResolution,
    HotpotQaFrozenArtifactManifest,
    HotpotQaLaunchHistoryRecorder,
)
from cygnus.adapters.verl_config import (
    GrpoRecipe,
    HotpotQaFullRecipe,
)

DEFAULT_PERSISTENT_ROOT = "/input2"
DEFAULT_PYTHON_EXECUTABLE = HotpotQaExperimentContract.PYTHON_EXECUTABLE
FIXED_GPU_MEM_UTIL = HotpotQaExperimentContract.GPU_MEMORY_UTILIZATION
FIXED_TENSOR_PARALLEL = HotpotQaExperimentContract.TENSOR_PARALLEL
FIXED_OPTIMIZER_OFFLOAD = HotpotQaExperimentContract.OPTIMIZER_OFFLOAD
FIXED_FSDP_OFFLOAD_POLICY = HotpotQaExperimentContract.FSDP_OFFLOAD_POLICY
FIXED_REWARD_NUM_WORKERS = HotpotQaExperimentContract.REWARD_NUM_WORKERS
FIXED_MAX_ACTOR_CKPT_TO_KEEP = HotpotQaExperimentContract.MAX_ACTOR_CHECKPOINTS
SAVE_CONTENTS = HotpotQaExperimentContract.CHECKPOINT_CONTENTS
LOAD_CONTENTS = HotpotQaExperimentContract.CHECKPOINT_CONTENTS
DEFAULT_SCORING_MAX_TOKENS = HotpotQaExperimentContract.SCORING_MAX_TOKENS
DEFAULT_SCORING_REASK_MAX_TOKENS = HotpotQaExperimentContract.SCORING_REASK_MAX_TOKENS
DEFAULT_SCORING_CONCURRENCY = HotpotQaExperimentContract.SCORING_CONCURRENCY
MIN_SCORING_CONTEXT = HotpotQaExperimentContract.MIN_SCORING_CONTEXT
RUN_NAME_PATTERN = re.compile(r"^hotpotqa-(full|smoke)-[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class HotpotQaLaunchSettings:
    """The complete launcher input for one full or smoke HotPotQA run."""

    experiment_mode: str
    run_name: str
    run_sha: str
    source_revision: str
    repo_root: Path
    project_root: Path
    verl_das_root: Path
    python_packages: Path
    model_path: Path
    data_dir: Path
    persistent_root: Path
    recipe_path: Path
    launcher_script: Path
    instance_name: str
    python_executable: str
    total_steps: int
    train_batch: int
    rollout_n: int
    mini_batch: int
    micro_batch: int
    max_prompt_len: int
    max_response_len: int
    max_model_len: int
    save_freq: int
    resume_mode: str
    health_enabled: bool
    confidence_source: str
    reward_domain: str
    reward_shape: str
    reward_tau: float | None
    deferred_scoring: bool
    scoring_max_tokens: int
    scoring_reask_max_tokens: int
    scoring_concurrency: int
    reward_num_workers: int
    gpu_mem_util: float
    tensor_parallel: int
    optimizer_offload: bool
    fsdp_offload_policy: bool


class HotpotQaLaunchSettingsReader:
    """Parses launcher environment variables into launch settings.

    Defaults encode the fixed full contract; smoke mode changes only the run
    scale (steps and prompts) and disables automatic resume. Value checks stay
    in ``HotpotQaLaunchContract`` so a rejection can name the contract field.
    """

    MODES = ("full", "smoke")
    SMOKE_TOTAL_STEPS = HotpotQaLaunchPolicy().profile("smoke").total_steps
    SMOKE_TRAIN_BATCH = HotpotQaLaunchPolicy().profile("smoke").train_batch
    SMOKE_MINI_BATCH = HotpotQaLaunchPolicy().profile("smoke").mini_batch
    SMOKE_SAVE_FREQ = HotpotQaLaunchPolicy().profile("smoke").save_frequency
    FULL_TOTAL_STEPS = HotpotQaLaunchPolicy().profile("full").total_steps
    FULL_TRAIN_BATCH = HotpotQaLaunchPolicy().profile("full").train_batch
    FULL_MINI_BATCH = HotpotQaLaunchPolicy().profile("full").mini_batch
    FULL_SAVE_FREQ = HotpotQaLaunchPolicy().profile("full").save_frequency

    def read(self, env: Mapping[str, str]) -> HotpotQaLaunchSettings:
        mode = str(env.get("EXPERIMENT_MODE", "full"))
        if mode not in self.MODES:
            raise ValueError(
                f"EXPERIMENT_MODE must be one of {self.MODES}, got {mode!r}"
            )
        smoke = mode == "smoke"
        run_name = str(env.get("RUN_NAME", ""))
        self._validate_run_name(run_name, mode)
        run_sha = str(
            env.get("RUN_SHA")
            or env.get("CYGNUS_SOURCE_REVISION")
            or "nogit"
        )
        source_revision = str(env.get("CYGNUS_SOURCE_REVISION") or run_sha)
        persistent_root = Path(
            env.get("PERSISTENT_ROOT", DEFAULT_PERSISTENT_ROOT)
        )
        return HotpotQaLaunchSettings(
            experiment_mode=mode,
            run_name=run_name,
            run_sha=run_sha,
            source_revision=source_revision,
            repo_root=Path(str(env.get("REPO_ROOT", ""))),
            project_root=Path(str(env.get("PROJECT_ROOT", ""))),
            verl_das_root=Path(str(env.get("VERL_DAS_ROOT", ""))),
            python_packages=Path(str(env.get("CYGNUS_PYTHON_PACKAGES", ""))),
            model_path=Path(str(env.get("MODEL_PATH", ""))),
            data_dir=Path(str(env.get("DATA_DIR", ""))),
            persistent_root=persistent_root,
            recipe_path=Path(str(env.get("RECIPE_PATH", ""))),
            launcher_script=Path(str(env.get("LAUNCHER_SCRIPT", ""))),
            instance_name=str(env.get("INSTANCE_NAME", "unknown")),
            python_executable=str(
                env.get("PYTHON_EXECUTABLE", DEFAULT_PYTHON_EXECUTABLE)
            ),
            total_steps=self._int(
                env,
                "TOTAL_STEPS",
                self.SMOKE_TOTAL_STEPS if smoke else self.FULL_TOTAL_STEPS,
            ),
            train_batch=self._int(
                env,
                "TRAIN_BATCH",
                self.SMOKE_TRAIN_BATCH if smoke else self.FULL_TRAIN_BATCH,
            ),
            rollout_n=self._int(env, "ROLLOUT_N", 32),
            mini_batch=self._int(
                env,
                "MINI_BATCH",
                self.SMOKE_MINI_BATCH if smoke else self.FULL_MINI_BATCH,
            ),
            micro_batch=self._int(env, "MICRO_BATCH", 1),
            max_prompt_len=self._int(env, "MAX_PROMPT_LEN", 3072),
            max_response_len=self._int(env, "MAX_RESPONSE_LEN", 1536),
            max_model_len=self._int(env, "MAX_MODEL_LEN", MIN_SCORING_CONTEXT),
            save_freq=self._int(
                env,
                "SAVE_FREQ",
                self.SMOKE_SAVE_FREQ if smoke else self.FULL_SAVE_FREQ,
            ),
            resume_mode=str(
                env.get("RESUME_MODE", "disable" if smoke else "auto")
            ),
            health_enabled=self._bool(env, "HEALTH_ENABLED", False),
            confidence_source=str(
                env.get("CONFIDENCE_SOURCE", "none")
            ),
            reward_domain=str(env.get("REWARD_DOMAIN", "qa")),
            reward_shape=str(env.get("REWARD_SHAPE", "paper")),
            reward_tau=self._optional_float(env, "REWARD_TAU"),
            deferred_scoring=self._bool(env, "DEFERRED_SCORING", True),
            scoring_max_tokens=self._int(
                env, "SCORING_MAX_TOKENS", DEFAULT_SCORING_MAX_TOKENS
            ),
            scoring_reask_max_tokens=self._int(
                env,
                "SCORING_REASK_MAX_TOKENS",
                DEFAULT_SCORING_REASK_MAX_TOKENS,
            ),
            scoring_concurrency=self._int(
                env, "SCORING_CONCURRENCY", DEFAULT_SCORING_CONCURRENCY
            ),
            reward_num_workers=self._int(
                env, "REWARD_NUM_WORKERS", FIXED_REWARD_NUM_WORKERS
            ),
            gpu_mem_util=self._float(env, "GPU_MEM_UTIL", FIXED_GPU_MEM_UTIL),
            tensor_parallel=self._int(
                env, "TENSOR_PARALLEL", FIXED_TENSOR_PARALLEL
            ),
            optimizer_offload=self._bool(
                env, "OPTIMIZER_OFFLOAD", FIXED_OPTIMIZER_OFFLOAD
            ),
            fsdp_offload_policy=self._bool(
                env, "FSDP_OFFLOAD_POLICY", FIXED_FSDP_OFFLOAD_POLICY
            ),
        )

    def _validate_run_name(self, run_name: str, mode: str) -> None:
        if (
            not run_name
            or not RUN_NAME_PATTERN.match(run_name)
            or ".." in run_name
        ):
            raise ValueError(
                f"invalid run name {run_name!r}: {mode} mode requires a "
                f"safe name starting with 'hotpotqa-{mode}-'"
            )
        prefix = f"hotpotqa-{mode}-"
        if not run_name.startswith(prefix):
            raise ValueError(
                f"invalid run name {run_name!r}: {mode} mode requires "
                f"prefix {prefix!r}"
            )

    def _int(self, env: Mapping[str, str], key: str, default: int) -> int:
        raw = env.get(key)
        if raw is None or raw == "":
            return default
        try:
            return int(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} must be an integer, got {raw!r}") from error

    def _float(self, env: Mapping[str, str], key: str, default: float) -> float:
        raw = env.get(key)
        if raw is None or raw == "":
            return default
        try:
            return float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key} must be a number, got {raw!r}") from error

    def _optional_float(self, env: Mapping[str, str], key: str) -> float | None:
        raw = env.get(key)
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{key} must be a number when set, got {raw!r}"
            ) from error

    def _bool(self, env: Mapping[str, str], key: str, default: bool) -> bool:
        raw = env.get(key)
        if raw is None or raw == "":
            return default
        lowered = str(raw).strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"{key} must be a boolean, got {raw!r}")


@dataclass(frozen=True)
class HotpotQaRunRoots:
    """Persistent run and checkpoint roots for one independent run identity."""

    run_root: Path
    run_dir: Path
    ckpt_dir: Path


@dataclass(frozen=True)
class HotpotQaRunEvidencePaths:
    """Diagnostics, deferred evidence, and actual device samples."""

    diag_dir: Path
    placeholder_diag_dir: Path
    evidence_dir: Path
    hy_smi_log: Path


@dataclass(frozen=True)
class HotpotQaFrozenRecordPaths:
    """The write-once launch records and append-only launch history."""

    launch_record: Path
    launch_env: Path
    recipe_overrides: Path
    launch_script: Path
    frozen_manifest: Path
    launch_history: Path


class HotpotQaRunLayout:
    """Composes roots, evidence, and frozen records without flattening state."""

    def __init__(self, settings: HotpotQaLaunchSettings) -> None:
        self.settings = settings
        run_root = settings.persistent_root / "cygnus" / settings.run_name
        run_dir = run_root / "runs"
        self.roots = HotpotQaRunRoots(run_root, run_dir, run_root / "checkpoints")
        self.evidence = HotpotQaRunEvidencePaths(
            run_dir / "reward_diagnostics",
            run_dir / "reward_diagnostics_rollout",
            run_dir / "deferred_scoring",
            run_dir / "hy_smi.log",
        )
        self.frozen_records = HotpotQaFrozenRecordPaths(
            run_dir / "launch_record.json",
            run_dir / "launch_env.txt",
            run_dir / "recipe_overrides.txt",
            run_dir / "launch.sh",
            run_dir / "frozen_artifacts.json",
            run_dir / "launch_history.jsonl",
        )

    @property
    def run_root(self) -> Path:
        return self.roots.run_root

    @property
    def run_dir(self) -> Path:
        return self.roots.run_dir

    @property
    def ckpt_dir(self) -> Path:
        return self.roots.ckpt_dir

    @property
    def diag_dir(self) -> Path:
        return self.evidence.diag_dir

    @property
    def placeholder_diag_dir(self) -> Path:
        return self.evidence.placeholder_diag_dir

    @property
    def evidence_dir(self) -> Path:
        return self.evidence.evidence_dir

    @property
    def launch_record(self) -> Path:
        return self.frozen_records.launch_record

    @property
    def launch_env(self) -> Path:
        return self.frozen_records.launch_env

    @property
    def recipe_overrides(self) -> Path:
        return self.frozen_records.recipe_overrides

    @property
    def launch_script(self) -> Path:
        return self.frozen_records.launch_script

    @property
    def frozen_manifest(self) -> Path:
        return self.frozen_records.frozen_manifest

    @property
    def launch_history(self) -> Path:
        return self.frozen_records.launch_history

    def required_directories(self) -> tuple[Path, ...]:
        return (
            self.roots.run_root,
            self.roots.run_dir,
            self.roots.ckpt_dir,
            self.evidence.diag_dir,
            self.evidence.placeholder_diag_dir,
            self.evidence.evidence_dir,
        )


class HotpotQaLaunchEnvironment:
    """Builds the canonical process and Ray environment for one launch."""

    def __init__(
        self, settings: HotpotQaLaunchSettings, layout: HotpotQaRunLayout
    ) -> None:
        self.settings = settings
        self.layout = layout

    def values(self) -> dict[str, str]:
        settings = self.settings
        layout = self.layout
        pythonpath = ":".join(
            str(path)
            for path in (
                settings.python_packages,
                settings.repo_root,
                settings.verl_das_root,
                settings.verl_das_root / "third_party" / "verl",
            )
        )
        return {
            "EXPERIMENT_MODE": settings.experiment_mode,
            "RUN_NAME": settings.run_name,
            "RUN_SHA": settings.run_sha,
            "CYGNUS_SOURCE_REVISION": settings.source_revision,
            "INSTANCE_NAME": settings.instance_name,
            "REPO_ROOT": str(settings.repo_root),
            "PROJECT_ROOT": str(settings.project_root),
            "VERL_DAS_ROOT": str(settings.verl_das_root),
            "CYGNUS_PYTHON_PACKAGES": str(settings.python_packages),
            "MODEL_PATH": str(settings.model_path),
            "DATA_DIR": str(settings.data_dir),
            "PERSISTENT_ROOT": str(settings.persistent_root),
            "RECIPE_PATH": str(settings.recipe_path),
            "LAUNCHER_SCRIPT": str(settings.launcher_script),
            "RUN_DIR": str(layout.run_dir),
            "CKPT_DIR": str(layout.ckpt_dir),
            "DIAG_DIR": str(layout.diag_dir),
            "PLACEHOLDER_DIAG_DIR": str(layout.placeholder_diag_dir),
            "EVIDENCE_DIR": str(layout.evidence_dir),
            "LAUNCH_RECORD_PATH": str(layout.launch_record),
            "RECIPE_OVERRIDES_PATH": str(layout.recipe_overrides),
            "VLLM_PLUGINS": "",
            "VERL_USE_EXTERNAL_MODULES": "cygnus.verlplugin",
            "PYTHON_EXECUTABLE": settings.python_executable,
            "PYTHONPATH": pythonpath,
            "CYGNUS_RUN_NAME": settings.run_name,
            "CYGNUS_CONFIDENCE_SOURCE": settings.confidence_source,
            "CYGNUS_ROLLOUT_N": str(settings.rollout_n),
            "CYGNUS_REWARD_DOMAIN": settings.reward_domain,
            "CYGNUS_REWARD_SHAPE": settings.reward_shape,
            "CYGNUS_DEFERRED_SCORING": "1" if settings.deferred_scoring else "0",
            "CYGNUS_DEFERRED_SCORING_DIR": str(layout.evidence_dir),
            "CYGNUS_DEFERRED_DIAGNOSTICS_DIR": str(layout.diag_dir),
            "CYGNUS_REWARD_DIAGNOSTICS_DIR": str(layout.placeholder_diag_dir),
            "CYGNUS_SCORING_MAX_TOKENS": str(settings.scoring_max_tokens),
            "CYGNUS_SCORING_REASK_MAX_TOKENS": str(
                settings.scoring_reask_max_tokens
            ),
            "CYGNUS_SCORING_CONCURRENCY": str(settings.scoring_concurrency),
            "CYGNUS_HEALTH_ENABLED": "1" if settings.health_enabled else "0",
        }

    def lines(self) -> str:
        return "".join(
            f"{key}={value}\n"
            for key, value in sorted(self.values().items())
        ) + "".join(
            f"{key}={value}\n"
            for key, value in (
                ("TOTAL_STEPS", str(self.settings.total_steps)),
                ("TRAIN_BATCH", str(self.settings.train_batch)),
                ("ROLLOUT_N", str(self.settings.rollout_n)),
                ("MINI_BATCH", str(self.settings.mini_batch)),
                ("MICRO_BATCH", str(self.settings.micro_batch)),
                ("MAX_PROMPT_LEN", str(self.settings.max_prompt_len)),
                ("MAX_RESPONSE_LEN", str(self.settings.max_response_len)),
                ("MAX_MODEL_LEN", str(self.settings.max_model_len)),
                ("SAVE_FREQ", str(self.settings.save_freq)),
                ("RESUME_MODE", self.settings.resume_mode),
            )
        )


class HotpotQaLaunchContract:
    """Refuses every undeclared HotPotQA mode or recipe combination."""

    def __init__(self, settings: HotpotQaLaunchSettings) -> None:
        self.settings = settings

    def validate(self) -> None:
        settings = self.settings
        errors: list[str] = []
        self._validate_identity(errors)
        self._validate_paths(errors)
        if settings.experiment_mode in ("full", "smoke"):
            expected = {
                key: (getattr(settings, attribute), wanted)
                for key, (attribute, wanted) in HotpotQaLaunchPolicy()
                .expected_values(settings.experiment_mode).items()
            }
            self._check_expected(errors, expected)
        else:
            errors.append(
                f"training.mode: unsupported experiment mode "
                f"{settings.experiment_mode!r}"
            )
        self._validate_common(errors)
        if errors:
            raise ValueError(
                "HotPotQA launch contract rejected the configuration: "
                + "; ".join(errors)
            )

    def effective_recipe(self, recipe: GrpoRecipe) -> GrpoRecipe:
        """Validate the frozen recipe and apply only the smoke scale."""
        HotpotQaFullRecipe(recipe).validate()
        if self.settings.experiment_mode == "full":
            return GrpoRecipe(dict(recipe.values))
        values = dict(recipe.values)
        values.update(HotpotQaLaunchPolicy().recipe_scale("smoke"))
        return GrpoRecipe(values)

    def overrides(
        self,
        recipe: GrpoRecipe,
        layout: HotpotQaRunLayout,
        environment: Mapping[str, str],
    ) -> list[str]:
        settings = self.settings
        overrides = recipe.overrides()
        runtime = [
            f"data.train_files={settings.data_dir / 'train.parquet'}",
            f"data.val_files={settings.data_dir / 'test.parquet'}",
            "data.dataloader_num_workers=0",
            f"actor_rollout_ref.model.path={settings.model_path}",
            "actor_rollout_ref.model.enable_gradient_checkpointing=True",
            "actor_rollout_ref.model.use_remove_padding=True",
            f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="
            f"{settings.micro_batch}",
            "actor_rollout_ref.actor.use_dynamic_bsz=false",
            "actor_rollout_ref.actor.fsdp_config.param_offload=false",
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload="
            f"{self._hydra_bool(settings.optimizer_offload)}",
            "actor_rollout_ref.actor.fsdp_config.offload_policy="
            f"{self._hydra_bool(settings.fsdp_offload_policy)}",
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.rollout.name=vllm",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size="
            f"{settings.tensor_parallel}",
            f"actor_rollout_ref.rollout.gpu_memory_utilization="
            f"{settings.gpu_mem_util}",
            "actor_rollout_ref.rollout.free_cache_engine=false",
            "actor_rollout_ref.rollout.enforce_eager=True",
            f"trainer.v1.sampler.custom_sampler.path="
            f"{settings.repo_root / 'cygnus' / 'adapters' / 'deferred_sampling.py'}",
            "trainer.v1.sampler.custom_sampler.name="
            "CygnusDeferredScoringReplayBuffer",
            f"reward.num_workers={settings.reward_num_workers}",
            "reward.reward_manager.source=importlib",
            "reward.reward_manager.name=VerlRewardManager",
            f"reward.reward_manager.module.path="
            f"{settings.repo_root / 'cygnus' / 'adapters' / 'verl_reward.py'}",
            "trainer.critic_warmup=0",
            "trainer.logger=[console,file]",
            "trainer.project_name=cygnus-hotpotqa-rubric-rlcr-async",
            f"trainer.experiment_name={settings.run_name}",
            "trainer.nnodes=1",
            f"trainer.n_gpus_per_node={HotpotQaExperimentContract.WORLD_SIZE}",
            "trainer.device=cuda",
            "trainer.val_before_train=False",
            "trainer.test_freq=-1",
            f"trainer.save_freq={settings.save_freq}",
            f"trainer.max_actor_ckpt_to_keep={FIXED_MAX_ACTOR_CKPT_TO_KEEP}",
            f"trainer.resume_mode={settings.resume_mode}",
            "trainer.del_local_ckpt_after_load=False",
            f"trainer.default_local_dir={layout.ckpt_dir}",
            f"+ray_kwargs.ray_init.num_gpus={HotpotQaExperimentContract.WORLD_SIZE}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_CLANG_PATH="
            "/opt/dtk/aillvm/bin/clang",
            "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_HIP_LLD_PATH="
            "/opt/dtk/aillvm/bin/ld.lld",
            "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CUDART_SO_PATH="
            "/opt/dtk/hip/lib/libgalaxyhip.so",
            '+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_PLUGINS=""',
            "+ray_kwargs.ray_init.runtime_env.env_vars.PYTORCH_ALLOC_CONF="
            "expandable_segments:True",
            "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin",
            f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="
            f"{environment['PYTHONPATH']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_CONFIDENCE_SOURCE="
            f"{environment['CYGNUS_CONFIDENCE_SOURCE']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_ROLLOUT_N="
            f'"{environment["CYGNUS_ROLLOUT_N"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_DOMAIN="
            f"{environment['CYGNUS_REWARD_DOMAIN']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE="
            f"{environment['CYGNUS_REWARD_SHAPE']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_DEFERRED_SCORING="
            f'"{environment["CYGNUS_DEFERRED_SCORING"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_DEFERRED_SCORING_DIR="
            f"{environment['CYGNUS_DEFERRED_SCORING_DIR']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_DEFERRED_DIAGNOSTICS_DIR="
            f"{environment['CYGNUS_DEFERRED_DIAGNOSTICS_DIR']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_REWARD_DIAGNOSTICS_DIR="
            f"{environment['CYGNUS_REWARD_DIAGNOSTICS_DIR']}",
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_SCORING_MAX_TOKENS="
            f'"{environment["CYGNUS_SCORING_MAX_TOKENS"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_SCORING_REASK_MAX_TOKENS="
            f'"{environment["CYGNUS_SCORING_REASK_MAX_TOKENS"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars."
            "CYGNUS_SCORING_CONCURRENCY="
            f'"{environment["CYGNUS_SCORING_CONCURRENCY"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_RUN_NAME="
            f'"{environment["CYGNUS_RUN_NAME"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_SOURCE_REVISION="
            f'"{environment["CYGNUS_SOURCE_REVISION"]}"',
            "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_HEALTH_ENABLED="
            f'"{environment["CYGNUS_HEALTH_ENABLED"]}"',
            f"hydra.run.dir={layout.run_dir / 'hydra'}",
        ]
        return overrides + runtime

    def record(
        self,
        recipe: GrpoRecipe,
        layout: HotpotQaRunLayout,
        environment: Mapping[str, str],
        overrides: list[str],
    ) -> dict[str, Any]:
        settings = self.settings
        return {
            "schema_version": 1,
            "run_name": settings.run_name,
            "experiment_mode": settings.experiment_mode,
            "instance": settings.instance_name,
            "source_revision": {
                "run_sha": settings.run_sha,
                "description": settings.source_revision,
            },
            "paths": {
                "model_path": str(settings.model_path),
                "data_dir": str(settings.data_dir),
                "persistent_root": str(settings.persistent_root),
                "run_dir": str(layout.run_dir),
                "ckpt_dir": str(layout.ckpt_dir),
                "diag_dir": str(layout.diag_dir),
                "placeholder_diag_dir": str(layout.placeholder_diag_dir),
                "evidence_dir": str(layout.evidence_dir),
                "recipe_path": str(settings.recipe_path),
                "launcher_script": str(settings.launcher_script),
                "repo_root": str(settings.repo_root),
                "project_root": str(settings.project_root),
                "verl_das_root": str(settings.verl_das_root),
                "python_packages": str(settings.python_packages),
            },
            "task": {
                "domain": "qa",
                "split_source": HotpotQaInputContract.DATA_SOURCE,
                "train_rows": HotpotQaInputContract.TRAIN_COUNT,
                "test_rows": HotpotQaInputContract.TEST_COUNT,
                "correctness": "exact",
                "judge": "normalized_exact_match",
                "rubric": "qa",
                "scoring_enters_loss": False,
            },
            "reward": {
                "domain": settings.reward_domain,
                "shape": settings.reward_shape,
                "tau": settings.reward_tau,
                "rubric": "qa",
                "outcome_judge": "normalized_exact_match",
                "confidence_source": settings.confidence_source,
                "deferred_scoring": settings.deferred_scoring,
                "scoring_source": "trainer_policy_deferred",
                "scoring_max_tokens": settings.scoring_max_tokens,
                "scoring_reask_max_tokens": settings.scoring_reask_max_tokens,
                "scoring_concurrency": settings.scoring_concurrency,
                "reward_num_workers": settings.reward_num_workers,
                "scoring_enters_loss": False,
            },
            "training": {
                "total_steps": settings.total_steps,
                "final_step": settings.total_steps,
                "final_checkpoint_required": True,
                "final_step_save_mechanism": "verl.v1.is_last_step",
                "save_freq": settings.save_freq,
                "resume_mode": settings.resume_mode,
                "train_batch": settings.train_batch,
                "rollout_n": settings.rollout_n,
                "mini_batch": settings.mini_batch,
                "micro_batch": settings.micro_batch,
                "max_prompt_len": settings.max_prompt_len,
                "max_response_len": settings.max_response_len,
                "max_model_len": settings.max_model_len,
                "max_actor_ckpt_to_keep": FIXED_MAX_ACTOR_CKPT_TO_KEEP,
                "save_contents": list(SAVE_CONTENTS),
                "load_contents": list(LOAD_CONTENTS),
                "del_local_ckpt_after_load": False,
                "optimizer": {
                    "lr": recipe.values["actor_rollout_ref.actor.optim.lr"],
                    "lr_scheduler_type": recipe.values[
                        "actor_rollout_ref.actor.optim.lr_scheduler_type"
                    ],
                    "lr_warmup_steps_ratio": recipe.values[
                        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"
                    ],
                    "clip_ratio": recipe.values[
                        "actor_rollout_ref.actor.clip_ratio"
                    ],
                    "ppo_epochs": recipe.values[
                        "actor_rollout_ref.actor.ppo_epochs"
                    ],
                    "loss_agg_mode": recipe.values[
                        "actor_rollout_ref.actor.loss_agg_mode"
                    ],
                    "adv_estimator": recipe.values[
                        "algorithm.adv_estimator"
                    ],
                    "norm_adv_by_std_in_grpo": recipe.values[
                        "algorithm.norm_adv_by_std_in_grpo"
                    ],
                    "use_kl_loss": recipe.values[
                        "actor_rollout_ref.actor.use_kl_loss"
                    ],
                    "kl_loss_coef": recipe.values[
                        "actor_rollout_ref.actor.kl_loss_coef"
                    ],
                    "seed": recipe.values["data.seed"],
                    "temperature": recipe.values[
                        "actor_rollout_ref.rollout.temperature"
                    ],
                    "filter_overlong_prompts": recipe.values[
                        "data.filter_overlong_prompts"
                    ],
                    "truncation": recipe.values["data.truncation"],
                },
            },
            "async": {
                "trainer_mode": recipe.values["trainer.v1.trainer_mode"],
                "num_warmup_batches": recipe.values[
                    "trainer.v1.colocate_async.num_warmup_batches"
                ],
                "max_off_policy_threshold": recipe.values[
                    "trainer.v1.sampler.max_off_policy_threshold"
                ],
                "rollout_logprobs": recipe.values[
                    "actor_rollout_ref.rollout.calculate_log_probs"
                ],
                "rollout_is": recipe.values[
                    "algorithm.rollout_correction.rollout_is"
                ],
                "rollout_is_threshold": recipe.values[
                    "algorithm.rollout_correction.rollout_is_threshold"
                ],
                "rollout_is_batch_normalize": recipe.values[
                    "algorithm.rollout_correction.rollout_is_batch_normalize"
                ],
            },
            "resources": {
                "instance": settings.instance_name,
                "n_gpus_per_node": HotpotQaExperimentContract.WORLD_SIZE,
                "tensor_parallel": settings.tensor_parallel,
                "gpu_mem_util": settings.gpu_mem_util,
                "optimizer_offload": settings.optimizer_offload,
                "fsdp_offload_policy": settings.fsdp_offload_policy,
                "vllm_plugins": environment["VLLM_PLUGINS"],
                "vllm_sleep_mode": False,
                "python_executable": settings.python_executable,
            },
            "health": {
                "enabled": settings.health_enabled,
                "training_health_generation": False,
            },
            "environment": dict(environment),
            "overrides": list(overrides),
        }

    def _validate_identity(self, errors: list[str]) -> None:
        settings = self.settings
        if (
            not settings.run_sha
            or settings.run_sha == "nogit"
            or not (
                settings.source_revision == settings.run_sha
                or settings.source_revision.startswith(settings.run_sha + "-")
            )
        ):
            errors.append(
                "source_revision: RUN_SHA must match the fixed deployed source "
                f"revision (RUN_SHA={settings.run_sha!r}, "
                f"CYGNUS_SOURCE_REVISION={settings.source_revision!r})"
            )
        prefix = f"hotpotqa-{settings.experiment_mode}-"
        if (
            not RUN_NAME_PATTERN.match(settings.run_name)
            or not settings.run_name.startswith(prefix)
            or ".." in settings.run_name
        ):
            errors.append(
                f"run_name: {settings.run_name!r} must start with {prefix!r}"
            )

    def _validate_paths(self, errors: list[str]) -> None:
        settings = self.settings
        persistent = str(settings.persistent_root)
        if (
            not persistent
            or not persistent.startswith("/")
            or persistent in ("/", "/root", "/tmp")
            or persistent.startswith("/root/")
            or persistent.startswith("/tmp/")
        ):
            errors.append(
                f"paths.persistent_root: unsafe non-persistent path {persistent!r}"
            )
        elif not (
            settings.persistent_root.is_dir()
            and os.access(settings.persistent_root, os.W_OK)
        ):
            errors.append(
                f"paths.persistent_root: must be an existing writable "
                f"directory: {persistent!r}"
            )
        if not (
            settings.model_path.is_dir()
            and os.access(settings.model_path, os.R_OK)
        ):
            errors.append(
                f"paths.model_path: model directory is not readable: "
                f"{str(settings.model_path)!r}"
            )
        if not (
            settings.data_dir.is_dir()
            and os.access(settings.data_dir / "train.parquet", os.R_OK)
            and os.access(settings.data_dir / "test.parquet", os.R_OK)
        ):
            errors.append(
                f"paths.data_dir: train.parquet and test.parquet must be "
                f"readable under {str(settings.data_dir)!r}"
            )
        for name, path in (
            ("paths.recipe_path", settings.recipe_path),
            ("paths.launcher_script", settings.launcher_script),
        ):
            if not (path.is_file() and os.access(path, os.R_OK)):
                errors.append(f"{name}: file is not readable: {str(path)!r}")

    def _validate_common(self, errors: list[str]) -> None:
        settings = self.settings
        self._check_expected(
            errors,
            {
                "training.rollout_n": (settings.rollout_n, HotpotQaExperimentContract.ROLLOUT_N),
                "training.micro_batch": (settings.micro_batch, HotpotQaExperimentContract.MICRO_BATCH),
                "training.max_prompt_len": (settings.max_prompt_len, HotpotQaExperimentContract.MAX_PROMPT_LENGTH),
                "training.max_response_len": (settings.max_response_len, HotpotQaExperimentContract.MAX_RESPONSE_LENGTH),
                "reward.domain": (settings.reward_domain, "qa"),
                "reward.shape": (settings.reward_shape, "paper"),
                "reward.tau": (settings.reward_tau, None),
                "reward.confidence_source": (settings.confidence_source, "none"),
                "reward.deferred_scoring": (settings.deferred_scoring, True),
                "reward.scoring_max_tokens": (settings.scoring_max_tokens, DEFAULT_SCORING_MAX_TOKENS),
                "reward.scoring_reask_max_tokens": (
                    settings.scoring_reask_max_tokens,
                    20,
                ),
                "reward.scoring_concurrency": (
                    settings.scoring_concurrency,
                    DEFAULT_SCORING_CONCURRENCY,
                ),
                "reward.reward_num_workers": (
                    settings.reward_num_workers,
                    FIXED_REWARD_NUM_WORKERS,
                ),
                "health.enabled": (settings.health_enabled, False),
                "resources.gpu_mem_util": (
                    settings.gpu_mem_util,
                    FIXED_GPU_MEM_UTIL,
                ),
                "resources.tensor_parallel": (
                    settings.tensor_parallel,
                    FIXED_TENSOR_PARALLEL,
                ),
                "resources.optimizer_offload": (
                    settings.optimizer_offload,
                    FIXED_OPTIMIZER_OFFLOAD,
                ),
                "resources.fsdp_offload_policy": (
                    settings.fsdp_offload_policy,
                    FIXED_FSDP_OFFLOAD_POLICY,
                ),
                "resources.python_executable": (
                    settings.python_executable,
                    DEFAULT_PYTHON_EXECUTABLE,
                ),
            },
        )
        if settings.max_model_len < MIN_SCORING_CONTEXT:
            errors.append(
                "training.max_model_len: scoring context budget must be at "
                f"least {MIN_SCORING_CONTEXT}, got {settings.max_model_len}"
            )

    def _check_expected(
        self,
        errors: list[str],
        expected: Mapping[str, tuple[Any, Any]],
    ) -> None:
        for name, (actual, wanted) in expected.items():
            if type(actual) is not type(wanted) or actual != wanted:
                errors.append(
                    f"{name}: got {actual!r} ({type(actual).__name__}), "
                    f"expected {wanted!r} ({type(wanted).__name__})"
                )

    def _hydra_bool(self, value: bool) -> str:
        return "true" if value else "false"


class HotpotQaFrozenRecordStore:
    """Reads, writes, and compares the write-once launch record."""

    def read(self, path: Path) -> dict[str, Any]:
        path = Path(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ValueError(f"{path}: cannot read frozen launch record: {error}") from error
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: invalid frozen launch record JSON: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: frozen launch record must be a JSON object")
        return payload

    def write(self, path: Path, record: Mapping[str, Any]) -> None:
        Path(path).write_text(
            json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def differences(
        self,
        frozen: Any,
        current: Any,
        prefix: str = "",
    ) -> list[str]:
        if isinstance(frozen, Mapping) and isinstance(current, Mapping):
            differences: list[str] = []
            for key in sorted(set(frozen) | set(current), key=str):
                key_path = f"{prefix}.{key}" if prefix else str(key)
                if key not in frozen:
                    differences.append(
                        f"{key_path}: missing from frozen record, "
                        f"current={current[key]!r}"
                    )
                elif key not in current:
                    differences.append(
                        f"{key_path}: missing from current configuration, "
                        f"frozen={frozen[key]!r}"
                    )
                else:
                    differences.extend(
                        self.differences(frozen[key], current[key], key_path)
                    )
            return differences
        if isinstance(frozen, list) and isinstance(current, list):
            if frozen == current:
                return []
            if len(frozen) == len(current):
                differences = []
                for index, (left, right) in enumerate(zip(frozen, current)):
                    differences.extend(
                        self.differences(left, right, f"{prefix}[{index}]")
                    )
                return differences
            return [
                f"{prefix}: frozen length {len(frozen)} != current length "
                f"{len(current)}"
            ]
        if type(frozen) is type(current) and frozen == current:
            return []
        return [f"{prefix}: frozen {frozen!r} != current {current!r}"]

    def validate_match(
        self, frozen: Mapping[str, Any], current: Mapping[str, Any]
    ) -> None:
        differences = self.differences(frozen, current)
        if differences:
            raise ValueError(
                "resume configuration does not match the frozen launch record: "
                + "; ".join(differences)
            )


class HotpotQaFrozenScriptWriter:
    """Creates the per-run launcher copy once, pinning every launch input."""

    def __init__(
        self,
        settings: HotpotQaLaunchSettings,
        layout: HotpotQaRunLayout,
    ) -> None:
        self.settings = settings
        self.layout = layout

    def write_once(self) -> None:
        target = self.layout.launch_script
        if target.exists():
            return
        source = self.settings.launcher_script.read_text(encoding="utf-8")
        pinned = self._pinned_values()
        lines = source.splitlines(keepends=True)
        missing: list[str] = []
        for key, value in pinned.items():
            replacement = f'{key}="{self._escape(value)}"\n'
            matches = [
                index
                for index, line in enumerate(lines)
                if line.startswith(f"{key}=")
            ]
            if matches:
                lines[matches[0]] = replacement
                for extra in reversed(matches[1:]):
                    lines.pop(extra)
            else:
                missing.append(f'{key}="{self._escape(value)}"')
        if missing:
            insert_at = 1 if lines and lines[0].startswith("#!") else 0
            block = [line + "\n" for line in missing]
            lines[insert_at:insert_at] = block
        target.write_text("".join(lines), encoding="utf-8")
        target.chmod(0o755)

    def _pinned_values(self) -> dict[str, str]:
        settings = self.settings
        return {
            "EXPERIMENT_MODE": settings.experiment_mode,
            "RUN_NAME": settings.run_name,
            "RUN_SHA": settings.run_sha,
            "CYGNUS_SOURCE_REVISION": settings.source_revision,
            "REPO_ROOT": str(settings.repo_root),
            "PROJECT_ROOT": str(settings.project_root),
            "VERL_DAS_ROOT": str(settings.verl_das_root),
            "CYGNUS_PYTHON_PACKAGES": str(settings.python_packages),
            "MODEL_PATH": str(settings.model_path),
            "DATA_DIR": str(settings.data_dir),
            "PERSISTENT_ROOT": str(settings.persistent_root),
            "RECIPE_PATH": str(settings.recipe_path),
            "LAUNCHER_SCRIPT": str(settings.launcher_script),
            "INSTANCE_NAME": settings.instance_name,
            "PYTHON_EXECUTABLE": settings.python_executable,
            "TOTAL_STEPS": str(settings.total_steps),
            "TRAIN_BATCH": str(settings.train_batch),
            "ROLLOUT_N": str(settings.rollout_n),
            "MINI_BATCH": str(settings.mini_batch),
            "MICRO_BATCH": str(settings.micro_batch),
            "MAX_PROMPT_LEN": str(settings.max_prompt_len),
            "MAX_RESPONSE_LEN": str(settings.max_response_len),
            "MAX_MODEL_LEN": str(settings.max_model_len),
            "SAVE_FREQ": str(settings.save_freq),
            "RESUME_MODE": settings.resume_mode,
            "HEALTH_ENABLED": "1" if settings.health_enabled else "0",
            "CONFIDENCE_SOURCE": settings.confidence_source,
            "REWARD_DOMAIN": settings.reward_domain,
            "REWARD_SHAPE": settings.reward_shape,
            "REWARD_TAU": (
                "" if settings.reward_tau is None else str(settings.reward_tau)
            ),
            "DEFERRED_SCORING": "1" if settings.deferred_scoring else "0",
            "SCORING_MAX_TOKENS": str(settings.scoring_max_tokens),
            "SCORING_REASK_MAX_TOKENS": str(settings.scoring_reask_max_tokens),
            "SCORING_CONCURRENCY": str(settings.scoring_concurrency),
            "REWARD_NUM_WORKERS": str(settings.reward_num_workers),
            "GPU_MEM_UTIL": str(settings.gpu_mem_util),
            "TENSOR_PARALLEL": str(settings.tensor_parallel),
            "OPTIMIZER_OFFLOAD": (
                "true" if settings.optimizer_offload else "false"
            ),
            "FSDP_OFFLOAD_POLICY": (
                "true" if settings.fsdp_offload_policy else "false"
            ),
        }

    def _escape(self, value: str) -> str:
        return (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("$", "\\$")
            .replace("`", "\\`")
        )


class HotpotQaPreparedRun:
    """The layout and frozen configuration for one prepared launch."""

    def __init__(
        self,
        layout: HotpotQaRunLayout,
        overrides: list[str],
        record: dict[str, Any],
        resumed: bool,
    ) -> None:
        self.layout = layout
        self.overrides = overrides
        self.record = record
        self.resumed = resumed


class HotpotQaRunPreparer:
    """Validates, freezes, or resumes one HotPotQA run directory."""

    def __init__(
        self,
        settings: HotpotQaLaunchSettings,
        store: HotpotQaFrozenRecordStore | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or HotpotQaFrozenRecordStore()

    def prepare(self, recipe: GrpoRecipe) -> HotpotQaPreparedRun:
        contract = HotpotQaLaunchContract(self.settings)
        contract.validate()
        effective = contract.effective_recipe(recipe)
        layout = HotpotQaRunLayout(self.settings)
        environment = HotpotQaLaunchEnvironment(
            self.settings, layout
        ).values()
        overrides = contract.overrides(effective, layout, environment)
        record = contract.record(effective, layout, environment, overrides)

        if layout.launch_record.exists():
            frozen = self.store.read(layout.launch_record)
            self.store.validate_match(frozen, record)
            HotpotQaFrozenArtifactManifest().validate(layout.run_dir)
            self._validate_frozen_overrides(layout, overrides)
            self._validate_frozen_environment(layout)
            resolution = self._resolve_checkpoint(layout)
            self._record_history(layout, "resumed", True, resolution)
            return HotpotQaPreparedRun(layout, overrides, frozen, resumed=True)

        for directory in layout.required_directories():
            directory.mkdir(parents=True, exist_ok=True)
        self.store.write(layout.launch_record, record)
        layout.recipe_overrides.write_text(
            "".join(line + "\n" for line in overrides), encoding="utf-8"
        )
        layout.launch_env.write_text(
            HotpotQaLaunchEnvironment(
                self.settings, layout
            ).lines(),
            encoding="utf-8",
        )
        HotpotQaFrozenScriptWriter(self.settings, layout).write_once()
        HotpotQaFrozenArtifactManifest().write(layout.run_dir)
        resolution = self._resolve_checkpoint(layout)
        self._record_history(layout, "prepared", False, resolution)
        return HotpotQaPreparedRun(layout, overrides, record, resumed=False)

    def _validate_frozen_environment(
        self, layout: HotpotQaRunLayout
    ) -> None:
        if not layout.launch_env.is_file():
            raise ValueError(
                f"frozen launch environment is missing: {layout.launch_env}"
            )
        expected = HotpotQaLaunchEnvironment(
            self.settings, layout
        ).lines()
        actual = layout.launch_env.read_text(encoding="utf-8")
        if actual != expected:
            raise ValueError(
                "frozen launch environment does not match the current "
                f"configuration: {layout.launch_env}"
            )

    def _resolve_checkpoint(
        self, layout: HotpotQaRunLayout
    ) -> HotpotQaCheckpointResolution:
        if self.settings.resume_mode != "auto":
            return HotpotQaCheckpointResolution(
                complete_steps=(),
                marker_value=None,
                resume_from_step=None,
                action="resume_disabled",
                marker_rewritten=False,
                marker_removed=False,
            )
        return HotpotQaCheckpointRecovery().resolve(
            layout.ckpt_dir, self.settings.total_steps
        )

    def _record_history(
        self,
        layout: HotpotQaRunLayout,
        event: str,
        resumed: bool,
        resolution: HotpotQaCheckpointResolution,
    ) -> None:
        HotpotQaLaunchHistoryRecorder().append(
            layout.run_dir,
            {
                "event": event,
                "resumed": resumed,
                "instance": self.settings.instance_name,
                "run_name": self.settings.run_name,
                "experiment_mode": self.settings.experiment_mode,
                "source_revision": {
                    "run_sha": self.settings.run_sha,
                    "source_revision": self.settings.source_revision,
                },
                "previous_exit_code": self._read_exit_code(layout),
                "resume_from_step": resolution.resume_from_step,
                "checkpoint_action": resolution.action,
                "checkpoint_marker_rewritten": resolution.marker_rewritten,
            },
        )

    def _read_exit_code(self, layout: HotpotQaRunLayout) -> int | None:
        path = layout.run_dir / "exit_code"
        if not path.is_file():
            return None
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError, ValueError):
            return None

    def _validate_frozen_overrides(
        self, layout: HotpotQaRunLayout, overrides: list[str]
    ) -> None:
        if not layout.recipe_overrides.exists():
            raise ValueError(
                f"frozen recipe overrides are missing: {layout.recipe_overrides}"
            )
        frozen_overrides = layout.recipe_overrides.read_text(
            encoding="utf-8"
        ).splitlines()
        if frozen_overrides != overrides:
            differences = self.store.differences(
                frozen_overrides, overrides, "overrides"
            )
            raise ValueError(
                "frozen recipe overrides do not match the current recipe: "
                + "; ".join(differences)
            )

class HotpotQaMountProbe(Protocol):
    """Verifies one input path sits on a dedicated external mount."""

    def validate(self, path: Path, role: str) -> None:
        """Raise when the path is not on a dedicated mount."""


class FindmntVolumeProbe:
    """Production mount probe backed by ``findmnt`` without writing anything."""

    def validate(self, path: Path, role: str) -> None:
        result = subprocess.run(
            ["findmnt", "-T", str(path), "-n", "-o", "TARGET,FSTYPE"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError(
                f"{role}: cannot identify the filesystem mount for {path}: "
                f"{result.stderr.strip()}"
            )
        fields = result.stdout.strip().splitlines()[0].split() if result.stdout.strip() else []
        if len(fields) < 2:
            raise ValueError(f"{role}: cannot parse mount for {path}")
        target, fstype = fields[0], fields[1]
        if target == "/" or fstype == "overlay":
            raise ValueError(
                f"{role}: path is not on a dedicated external mount: "
                f"{path} ({target}, {fstype})"
            )


class HotpotQaGpuProbe(Protocol):
    """Reports visible accelerator count in the frozen Python environment."""

    def device_count(self) -> int:
        """Return the number of visible accelerator devices."""


class TorchGpuVisibilityProbe:
    """Production GPU probe that asks the DCU Python for device count."""

    def __init__(self, python_executable: str = DEFAULT_PYTHON_EXECUTABLE) -> None:
        self.python_executable = python_executable

    def device_count(self) -> int:
        result = subprocess.run(
            [
                self.python_executable,
                "-c",
                "import torch; print(torch.cuda.device_count())",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError(
                "GPU visibility probe failed: " + result.stderr.strip()
            )
        try:
            return int(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as error:
            raise ValueError(
                "GPU visibility probe returned no device count: "
                f"{result.stdout!r}"
            ) from error


class HotpotQaSourceRevisionProbe(Protocol):
    """Reads the deployed Git revision and its dirty description."""

    def current(self, repo_root: Path) -> tuple[str, str]:
        """Return ``(short HEAD, source_revision description)``."""


class GitSourceRevisionProbe:
    """Production revision probe using the repository helper script."""

    def current(self, repo_root: Path) -> tuple[str, str]:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if head.returncode != 0:
            raise ValueError(
                "source deployment has no Git revision: "
                f"{repo_root}: {head.stderr.strip()}"
            )
        helper = repo_root / "scripts" / "source_revision.sh"
        description = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" && source_revision "$2"',
                "_",
                str(helper),
                str(repo_root),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if description.returncode != 0:
            raise ValueError(
                "cannot describe source revision: " + description.stderr.strip()
            )
        return head.stdout.strip(), description.stdout.strip()


class HotpotQaVerlProbe(Protocol):
    """Checks the pinned verl checkout without mutating the tree."""

    def validate(self, verl_das_root: Path) -> None:
        """Raise unless the deployment matches the pinned revision."""


class PinnedVerlProbe:
    """Production checkout probe invoking ``check_verl.sh`` read-only."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def validate(self, verl_das_root: Path) -> None:
        script = self.repo_root / "scripts" / "check_verl.sh"
        result = subprocess.run(
            ["bash", str(script)],
            env={
                **os.environ,
                "VERL_DAS_ROOT": str(verl_das_root),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError(f"verl-das must be clean and pinned: {result.stderr.strip()}")


class HotpotQaEnvironmentProbe(Protocol):
    """Checks the frozen Python package environment imports cleanly."""

    def validate(self, settings: HotpotQaLaunchSettings) -> None:
        """Raise when the DCU Python environment is unusable."""


class FrozenPythonEnvironmentProbe:
    """Production import probe using the explicit DCU Python interpreter."""

    def validate(self, settings: HotpotQaLaunchSettings) -> None:
        if not os.access(settings.python_executable, os.X_OK):
            raise ValueError(
                "configured Python executable is not executable: "
                f"{settings.python_executable}"
            )
        pythonpath = ":".join(
            str(path)
            for path in (
                settings.python_packages,
                settings.repo_root,
                settings.verl_das_root,
                settings.verl_das_root / "third_party" / "verl",
            )
        )
        result = subprocess.run(
            [
                settings.python_executable,
                "-c",
                "import torch, vllm, ray, verl, cygnus.adapters.verl_reward",
            ],
            env={
                **os.environ,
                "PYTHONPATH": pythonpath,
                "VLLM_PLUGINS": "",
                "VERL_USE_EXTERNAL_MODULES": "cygnus.verlplugin",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError(
                "the frozen PYTHONPATH cannot import torch, vllm, ray and "
                f"the Cygnus reward adapter: {result.stderr.strip()}"
            )


class HotpotQaPluginProbe(Protocol):
    """Verifies vLLM selects no external platform or general plugins."""

    def validate(self, settings: HotpotQaLaunchSettings) -> None:
        """Raise when a plugin is selected."""


class VllmPluginProbe:
    """Production plugin probe reporting the selected vLLM plugins."""

    PLATFORM_CHECK = (
        "import importlib.metadata as md\n"
        "from vllm.plugins import load_plugins_by_group\n"
        "for group in ('vllm.platform_plugins', 'vllm.general_plugins'):\n"
        "    selected = load_plugins_by_group(group)\n"
        "    if selected:\n"
        "        raise SystemExit(f'{group} selected {sorted(selected)}')\n"
        "print('no vllm plugins selected')\n"
    )

    def validate(self, settings: HotpotQaLaunchSettings) -> None:
        pythonpath = ":".join(
            str(path)
            for path in (
                settings.python_packages,
                settings.repo_root,
                settings.verl_das_root,
                settings.verl_das_root / "third_party" / "verl",
            )
        )
        result = subprocess.run(
            [settings.python_executable, "-c", self.PLATFORM_CHECK],
            env={
                **os.environ,
                "PYTHONPATH": pythonpath,
                "VLLM_PLUGINS": "",
                "VERL_USE_EXTERNAL_MODULES": "cygnus.verlplugin",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise ValueError(
                "VLLM_PLUGINS must select no plugins: "
                + (result.stderr.strip() or result.stdout.strip())
            )


@dataclass(frozen=True)
class HotpotQaPrecheckProbes:
    """Host probes used by the read-only precheck (injectable for tests)."""

    mounts: HotpotQaMountProbe
    gpus: HotpotQaGpuProbe
    revision: HotpotQaSourceRevisionProbe
    verl_checkout: HotpotQaVerlProbe
    environment: HotpotQaEnvironmentProbe
    plugins: HotpotQaPluginProbe
    row_reader: ParquetRowReaderPort

    def check_checkout(self, settings: HotpotQaLaunchSettings) -> None:
        self.verl_checkout.validate(settings.verl_das_root)

    @classmethod
    def production(cls, settings: HotpotQaLaunchSettings) -> "HotpotQaPrecheckProbes":
        return cls(
            mounts=FindmntVolumeProbe(),
            gpus=TorchGpuVisibilityProbe(settings.python_executable),
            revision=GitSourceRevisionProbe(),
            verl_checkout=PinnedVerlProbe(settings.repo_root),
            environment=FrozenPythonEnvironmentProbe(),
            plugins=VllmPluginProbe(),
            row_reader=ParquetRowReader(),
        )


@dataclass(frozen=True)
class HotpotQaPrecheckReport:
    """Read-only precheck summary returned when every check passes."""

    checks: tuple[str, ...]
    status: str = "OK"

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "checks": list(self.checks)}


class HotpotQaPrecheck:
    """Validates the host and inputs without creating a run site or Ray."""

    def __init__(
        self,
        settings: HotpotQaLaunchSettings,
        probes: HotpotQaPrecheckProbes | None = None,
    ) -> None:
        self.settings = settings
        self.probes = probes or HotpotQaPrecheckProbes.production(settings)

    def run(self) -> HotpotQaPrecheckReport:
        settings = self.settings
        contract = HotpotQaLaunchContract(settings)
        contract.validate()
        self._check_deployment_paths()
        recipe = GrpoRecipe.load(settings.recipe_path)
        try:
            contract.effective_recipe(recipe)
        except ValueError as error:
            raise ValueError(f"recipe: {error}") from error

        checks: list[str] = ["recipe"]
        failures: list[str] = []
        self._run_check(
            "volumes",
            checks,
            failures,
            lambda: self._check_volumes(),
        )
        self._run_check(
            "gpus",
            checks,
            failures,
            lambda: self._check_gpus(),
        )
        self._run_check(
            "source_revision",
            checks,
            failures,
            lambda: self._check_revision(),
        )
        self._run_check(
            "verl_checkout",
            checks,
            failures,
            lambda: self.probes.check_checkout(settings),
        )
        self._run_check(
            "python_environment",
            checks,
            failures,
            lambda: self._check_python_environment(),
        )
        self._run_check(
            "vllm_plugins",
            checks,
            failures,
            lambda: self._check_plugins(),
        )
        self._run_check(
            "input_rows",
            checks,
            failures,
            lambda: self._check_input_rows(),
        )
        if failures:
            raise ValueError(
                "HotPotQA precheck failed: " + "; ".join(failures)
            )
        return HotpotQaPrecheckReport(checks=tuple(checks))

    def _check_deployment_paths(self) -> None:
        settings = self.settings
        if not settings.python_packages.is_dir():
            raise ValueError(
                "Python package directory is missing: "
                f"{settings.python_packages}"
            )
        if not (
            settings.verl_das_root / "third_party" / "verl" / "verl"
        ).is_dir():
            raise ValueError(
                "pinned verl-das base is missing: "
                f"{settings.verl_das_root}"
            )

    def _check_volumes(self) -> None:
        settings = self.settings
        self.probes.mounts.validate(settings.model_path, "model")
        self.probes.mounts.validate(settings.data_dir, "data")
        self.probes.mounts.validate(
            settings.persistent_root, "persistent_root"
        )

    def _check_gpus(self) -> None:
        count = self.probes.gpus.device_count()
        if count != 8:
            raise ValueError(
                f"HotPotQA requires all 8 GPUs; visible device count is {count}"
            )

    def _check_revision(self) -> None:
        settings = self.settings
        head, description = self.probes.revision.current(settings.repo_root)
        if head != settings.run_sha or description != settings.source_revision:
            raise ValueError(
                "source revision mismatch: deployed "
                f"{head} ({description}), launch expects "
                f"{settings.run_sha} ({settings.source_revision})"
            )

    def _check_python_environment(self) -> None:
        self.probes.environment.validate(self.settings)

    def _check_plugins(self) -> None:
        self.probes.plugins.validate(self.settings)

    def _check_input_rows(self) -> None:
        settings = self.settings
        train_rows = self.probes.row_reader.read(
            settings.data_dir / "train.parquet"
        )
        test_rows = self.probes.row_reader.read(
            settings.data_dir / "test.parquet"
        )
        HotpotQaInputContract().validate_full(train_rows, test_rows)

    def _run_check(self, name, checks, failures, action) -> None:
        try:
            action()
        except Exception as error:
            failures.append(f"{name}: {error}")
        else:
            checks.append(name)
