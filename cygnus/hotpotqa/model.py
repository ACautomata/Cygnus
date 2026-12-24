"""Inner HotPotQA contracts shared by launch, recovery, evaluation, and reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import re
from pathlib import Path
from typing import Any


class HotpotQaRunMode(str, Enum):
    """The only permitted experiment scales."""

    FULL = "full"
    SMOKE = "smoke"


@dataclass(frozen=True)
class HotpotQaScale:
    """One optimizer/prompt scale and its checkpoint cadence."""

    total_steps: int
    train_batch: int
    mini_batch: int
    save_frequency: int
    resume_mode: str

    @property
    def save_steps(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                set(
                    range(
                        self.save_frequency,
                        self.total_steps + 1,
                        self.save_frequency,
                    )
                )
                | {self.total_steps}
            )
        )


class HotpotQaExperimentContract:
    """The fixed QA training budgets shared by every outer adapter."""

    FULL = HotpotQaScale(312, 64, 64, 60, "auto")
    SMOKE = HotpotQaScale(4, 2, 2, 4, "disable")
    ROLLOUT_N = 32
    MICRO_BATCH = 1
    MAX_PROMPT_LENGTH = 3072
    MAX_RESPONSE_LENGTH = 1536
    MIN_SCORING_CONTEXT = 7168
    WORLD_SIZE = 8
    SCORING_MAX_TOKENS = 512
    SCORING_REASK_MAX_TOKENS = 20
    SCORING_CONCURRENCY = 64
    PYTHON_EXECUTABLE = "/usr/bin/python3"
    TENSOR_PARALLEL = 1
    GPU_MEMORY_UTILIZATION = 0.35
    OPTIMIZER_OFFLOAD = False
    FSDP_OFFLOAD_POLICY = True
    REWARD_NUM_WORKERS = 8
    MAX_ACTOR_CHECKPOINTS = 1000
    CHECKPOINT_CONTENTS = ("model", "optimizer", "extra")

    def scale(self, mode: HotpotQaRunMode | str) -> HotpotQaScale:
        try:
            resolved = HotpotQaRunMode(mode)
        except ValueError as error:
            raise ValueError(f"unsupported HotPotQA experiment mode: {mode!r}") from error
        return self.FULL if resolved is HotpotQaRunMode.FULL else self.SMOKE


@dataclass(frozen=True)
class RecoveredHotpotQaExample:
    """Sample identity recovered from parquet metadata, never prompt text."""

    question: str
    gold_answer: str
    split: str
    index: int
    task: str
    correctness: str


@dataclass(frozen=True)
class HotpotQaDatasetSummary:
    train_count: int
    test_count: int


class HotpotQaDatasetContract:
    """Guards the 20,000 train / 500 held-out test input invariant."""

    TRAIN_COUNT = 20_000
    TEST_COUNT = 500
    DATA_SOURCE = "mehuldamani/hotpot_qa"

    def validate_full(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        test_rows: Sequence[Mapping[str, Any]],
    ) -> HotpotQaDatasetSummary:
        if len(train_rows) != self.TRAIN_COUNT:
            raise ValueError(
                f"full HotPotQA-Modified train split must have exactly "
                f"{self.TRAIN_COUNT:,} rows, got {len(train_rows)}"
            )
        if len(test_rows) != self.TEST_COUNT:
            raise ValueError(
                f"full HotPotQA-Modified held-out test split must have exactly "
                f"{self.TEST_COUNT} rows, got {len(test_rows)}"
            )
        train_keys: set[tuple[str, str]] = set()
        for index, row in enumerate(train_rows):
            self._validate_row(row, "train", index)
            train_keys.add(self._identity_key(row))
        test_keys: set[tuple[str, str]] = set()
        for index, row in enumerate(test_rows):
            self._validate_row(row, "test", index)
            key = self._identity_key(row)
            if key in train_keys or key in test_keys:
                raise ValueError(
                    f"held-out test row {index} overlaps train or test identity: {key}"
                )
            test_keys.add(key)
        return HotpotQaDatasetSummary(len(train_rows), len(test_rows))

    def recover_example(self, row: Mapping[str, Any]) -> RecoveredHotpotQaExample:
        extra_info = row.get("extra_info")
        reward_model = row.get("reward_model")
        if not isinstance(extra_info, Mapping):
            raise ValueError("row extra_info must be a mapping")
        if not isinstance(reward_model, Mapping):
            raise ValueError("row reward_model must be a mapping")
        question = extra_info.get("question")
        gold_answer = reward_model.get("ground_truth")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("row extra_info.question must be non-empty")
        if not isinstance(gold_answer, str) or not gold_answer.strip():
            raise ValueError("row reward_model.ground_truth must be non-empty")
        if not isinstance(extra_info.get("answer"), str) or not str(
            extra_info.get("answer")
        ).strip():
            raise ValueError("row extra_info.answer must be non-empty")
        task = extra_info.get("task")
        correctness = extra_info.get("correctness")
        if task != "qa":
            raise ValueError(f"row task must be 'qa', got {task!r}")
        if correctness != "exact" or extra_info.get("judge") != "normalized_exact_match":
            raise ValueError(
                "row correctness/judge must select exact normalized_exact_match, "
                f"got {correctness!r}/{extra_info.get('judge')!r}"
            )
        split = extra_info.get("split")
        if split not in ("train", "test"):
            raise ValueError(f"row split must be 'train' or 'test', got {split!r}")
        index = extra_info.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError(f"row index must be a non-negative int, got {index!r}")
        return RecoveredHotpotQaExample(
            question=question,
            gold_answer=gold_answer,
            split=split,
            index=index,
            task=task,
            correctness=correctness,
        )

    def _validate_row(
        self, row: Mapping[str, Any], split: str, position: int
    ) -> None:
        if row.get("data_source") != self.DATA_SOURCE:
            raise ValueError(
                f"{split} row {position} data_source must be {self.DATA_SOURCE!r}, "
                f"got {row.get('data_source')!r}"
            )
        if row.get("ability") != "qa":
            raise ValueError(
                f"{split} row {position} ability must be 'qa', got {row.get('ability')!r}"
            )
        recovered = self.recover_example(row)
        if recovered.split != split:
            raise ValueError(
                f"{split} row {position} declares split {recovered.split!r}"
            )
        if recovered.index != position:
            raise ValueError(
                f"{split} row {position} has unstable index {recovered.index}; "
                f"expected {position}"
            )
        prompt = row.get("prompt")
        if not isinstance(prompt, Sequence) or not prompt:
            raise ValueError(f"{split} row {position} has an empty prompt")
        extra_info = row["extra_info"]
        assert isinstance(extra_info, Mapping)
        if extra_info.get("answer") != recovered.gold_answer:
            raise ValueError(
                f"{split} row {position} extra_info.answer disagrees with ground_truth"
            )

    def _identity_key(self, row: Mapping[str, Any]) -> tuple[str, str]:
        extra_info = row["extra_info"]
        assert isinstance(extra_info, Mapping)
        return (
            str(extra_info.get("source_id") or ""),
            str(extra_info["question"]),
        )


class HotpotQaCheckpointContract:
    """Names the files that make every saved optimizer step recoverable."""

    def __init__(self) -> None:
        self.experiment = HotpotQaExperimentContract()

    def required_rank_files(self) -> tuple[str, ...]:
        return tuple(
            f"actor/{prefix}_world_size_{self.experiment.WORLD_SIZE}_rank_{rank}.pt"
            for prefix in ("model", "optim", "extra_state")
            for rank in range(self.experiment.WORLD_SIZE)
        )

    def required_step_files(self, step: int) -> tuple[Path, ...]:
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError("checkpoint step must be a positive integer")
        return (
            Path("data.pt"),
            Path("actor/fsdp_config.json"),
            Path("actor/huggingface/config.json"),
            *(Path(relative) for relative in self.required_rank_files()),
        )

    def recoverable_final_step(self, mode: HotpotQaRunMode | str) -> int:
        return self.experiment.scale(mode).total_steps


@dataclass(frozen=True)
class HotpotQaLaunchProfile:
    """All scale-dependent launcher decisions in one inner business value."""

    total_steps: int
    train_batch: int
    mini_batch: int
    save_frequency: int
    resume_mode: str

    def recipe_values(self) -> dict[str, int]:
        return {
            "trainer.total_training_steps": self.total_steps,
            "data.train_batch_size": self.train_batch,
            "actor_rollout_ref.actor.ppo_mini_batch_size": self.mini_batch,
        }


class HotpotQaLaunchPolicy:
    """Owns full/smoke defaults and shared mode-independent launch budgets."""

    def __init__(self) -> None:
        self.experiment = HotpotQaExperimentContract()

    def profile(self, mode: HotpotQaRunMode | str) -> HotpotQaLaunchProfile:
        scale = self.experiment.scale(mode)
        return HotpotQaLaunchProfile(
            scale.total_steps,
            scale.train_batch,
            scale.mini_batch,
            scale.save_frequency,
            scale.resume_mode,
        )

    def expected_values(self, mode: HotpotQaRunMode | str) -> dict[str, tuple[str, Any]]:
        scale = self.profile(mode)
        return {
            "training.total_steps": ("total_steps", scale.total_steps),
            "training.train_batch": ("train_batch", scale.train_batch),
            "training.mini_batch": ("mini_batch", scale.mini_batch),
            "training.save_freq": ("save_freq", scale.save_frequency),
            "training.resume_mode": ("resume_mode", scale.resume_mode),
        }

    def recipe_scale(self, mode: HotpotQaRunMode | str) -> dict[str, int]:
        return self.profile(mode).recipe_values()


class HotpotQaTrainingContract:
    """Mode-independent optimizer, asynchronous sampler, and TIS recipe values."""

    RECIPE_VALUES: dict[str, Any] = {
        "trainer.total_epochs": 1,
        "data.max_prompt_length": HotpotQaExperimentContract.MAX_PROMPT_LENGTH,
        "data.max_response_length": HotpotQaExperimentContract.MAX_RESPONSE_LENGTH,
        "data.filter_overlong_prompts": False,
        "data.truncation": "left",
        "data.shuffle": True,
        "data.seed": 43,
        "actor_rollout_ref.rollout.n": HotpotQaExperimentContract.ROLLOUT_N,
        "actor_rollout_ref.rollout.temperature": 0.7,
        "actor_rollout_ref.rollout.seed": 43,
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.actor.optim.lr": 1.0e-6,
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "constant",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.05,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        "actor_rollout_ref.actor.entropy_coeff": 0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.clip_ratio": 0.2,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.data_loader_seed": 43,
        "actor_rollout_ref.actor.fsdp_config.seed": 43,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": False,
        "algorithm.use_kl_in_reward": False,
        "algorithm.kl_ctrl.kl_coef": 0.0,
        "trainer.v1.trainer_mode": "colocate_async",
        "trainer.v1.colocate_async.num_warmup_batches": 1,
        "trainer.v1.sampler.max_off_policy_threshold": 8,
        "algorithm.rollout_correction.rollout_is": "token",
        "algorithm.rollout_correction.rollout_is_threshold": 2.0,
        "algorithm.rollout_correction.rollout_is_batch_normalize": False,
        "+actor_rollout_ref.rollout.enable_sleep_mode": False,
    }
    OPTIMIZER_RECORD_KEYS = {
        "lr": "actor_rollout_ref.actor.optim.lr",
        "lr_scheduler_type": "actor_rollout_ref.actor.optim.lr_scheduler_type",
        "lr_warmup_steps_ratio": "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
        "clip_ratio": "actor_rollout_ref.actor.clip_ratio",
        "ppo_epochs": "actor_rollout_ref.actor.ppo_epochs",
        "loss_agg_mode": "actor_rollout_ref.actor.loss_agg_mode",
        "adv_estimator": "algorithm.adv_estimator",
        "norm_adv_by_std_in_grpo": "algorithm.norm_adv_by_std_in_grpo",
        "use_kl_loss": "actor_rollout_ref.actor.use_kl_loss",
        "kl_loss_coef": "actor_rollout_ref.actor.kl_loss_coef",
        "seed": "data.seed",
        "temperature": "actor_rollout_ref.rollout.temperature",
        "filter_overlong_prompts": "data.filter_overlong_prompts",
        "truncation": "data.truncation",
    }


class HotpotQaFrozenRecordPolicy:
    """Validates the immutable launch facts against the same inner contract."""

    def errors(
        self,
        record: Mapping[str, Any],
        environment: Mapping[str, str],
        overrides_text: str,
        run_dir: Path,
    ) -> list[str]:
        errors: list[str] = []
        mode = record.get("experiment_mode")
        if mode not in ("full", "smoke"):
            return [f"experiment_mode 必须是 full 或 smoke，实际 {mode!r}"]
        profile = HotpotQaLaunchPolicy().profile(mode)
        self._check_identity(errors, record, environment, mode)
        self._check_training(errors, record, profile)
        self._check_reward(errors, record)
        self._check_resources(errors, record)
        self._check_paths(errors, record, run_dir)
        self._check_environment(errors, environment, record)
        self._check_overrides(errors, overrides_text, record)
        return errors

    def _check_identity(self, errors: list[str], record: Mapping[str, Any], environment: Mapping[str, str], mode: str) -> None:
        run_name = str(record.get("run_name") or "")
        if (
            environment.get("EXPERIMENT_MODE") != mode
            or run_name != environment.get("RUN_NAME")
            or run_name != environment.get("CYGNUS_RUN_NAME")
        ):
            errors.append("run_name/experiment_mode 与冻结环境不一致")
        if not run_name.startswith(f"hotpotqa-{mode}-"):
            errors.append(f"run_name 必须以 hotpotqa-{mode}- 开头: {run_name!r}")
        source = record.get("source_revision")
        if not isinstance(source, Mapping):
            errors.append("source_revision 缺失")
        else:
            run_sha = str(source.get("run_sha") or "")
            description = str(source.get("description") or "")
            if (
                not run_sha or run_sha == "nogit"
                or not (description == run_sha or description.startswith(run_sha + "-"))
            ):
                errors.append("source_revision 与固定源码 revision 不一致")

    def _check_training(self, errors: list[str], record: Mapping[str, Any], profile: HotpotQaLaunchProfile) -> None:
        contract = HotpotQaExperimentContract
        training = record.get("training")
        if not isinstance(training, Mapping):
            errors.append("training 记录缺失")
            return
        expected = {
            "total_steps": profile.total_steps,
            "final_step": profile.total_steps,
            "save_freq": profile.save_frequency,
            "resume_mode": profile.resume_mode,
            "train_batch": profile.train_batch,
            "mini_batch": profile.mini_batch,
            "rollout_n": contract.ROLLOUT_N,
            "micro_batch": contract.MICRO_BATCH,
            "max_prompt_len": contract.MAX_PROMPT_LENGTH,
            "max_response_len": contract.MAX_RESPONSE_LENGTH,
            "final_checkpoint_required": True,
            "final_step_save_mechanism": "verl.v1.is_last_step",
            "del_local_ckpt_after_load": False,
        }
        for key, wanted in expected.items():
            self._expect_value(errors, f"training.{key}", training.get(key), wanted)
        max_model_len = training.get("max_model_len")
        if isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < contract.MIN_SCORING_CONTEXT:
            errors.append(f"training.max_model_len 必须 >= {contract.MIN_SCORING_CONTEXT}")
        keep = training.get("max_actor_ckpt_to_keep")
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < contract.MAX_ACTOR_CHECKPOINTS:
            errors.append(f"training.max_actor_ckpt_to_keep 必须 >= {contract.MAX_ACTOR_CHECKPOINTS}")
        for key in ("save_contents", "load_contents"):
            values = training.get(key)
            if not isinstance(values, list) or any(item not in values for item in contract.CHECKPOINT_CONTENTS):
                errors.append(f"training.{key} 不完整")
        task = record.get("task")
        if not isinstance(task, Mapping):
            errors.append("task 记录缺失")
        else:
            for key, wanted in {
                "domain": "qa", "split_source": HotpotQaDatasetContract.DATA_SOURCE,
                "train_rows": HotpotQaDatasetContract.TRAIN_COUNT,
                "test_rows": HotpotQaDatasetContract.TEST_COUNT,
                "correctness": "exact", "judge": "normalized_exact_match",
                "rubric": "qa", "scoring_enters_loss": False,
            }.items():
                self._expect_value(errors, f"task.{key}", task.get(key), wanted)
        optimizer = training.get("optimizer")
        if not isinstance(optimizer, Mapping):
            errors.append("training.optimizer 记录缺失")
        else:
            for key, recipe_key in HotpotQaTrainingContract.OPTIMIZER_RECORD_KEYS.items():
                self._expect_value(
                    errors, f"training.optimizer.{key}", optimizer.get(key),
                    HotpotQaTrainingContract.RECIPE_VALUES[recipe_key],
                )
        async_values = record.get("async")
        if not isinstance(async_values, Mapping):
            errors.append("async 记录缺失")
        else:
            for key, wanted in {
                "trainer_mode": "colocate_async", "num_warmup_batches": 1,
                "max_off_policy_threshold": 8, "rollout_logprobs": True,
                "rollout_is": "token", "rollout_is_threshold": 2.0,
                "rollout_is_batch_normalize": False,
            }.items():
                self._expect_value(errors, f"async.{key}", async_values.get(key), wanted)

    def _check_reward(self, errors: list[str], record: Mapping[str, Any]) -> None:
        reward = record.get("reward")
        if not isinstance(reward, Mapping):
            errors.append("reward 记录缺失")
            return
        for key, wanted in {
            "domain": "qa", "shape": "paper", "tau": None, "rubric": "qa",
            "outcome_judge": "normalized_exact_match", "confidence_source": "none",
            "deferred_scoring": True, "scoring_source": "trainer_policy_deferred",
            "scoring_max_tokens": HotpotQaExperimentContract.SCORING_MAX_TOKENS,
            "scoring_reask_max_tokens": HotpotQaExperimentContract.SCORING_REASK_MAX_TOKENS,
            "scoring_concurrency": HotpotQaExperimentContract.SCORING_CONCURRENCY,
            "reward_num_workers": HotpotQaExperimentContract.REWARD_NUM_WORKERS,
            "scoring_enters_loss": False,
        }.items():
            self._expect_value(errors, f"reward.{key}", reward.get(key), wanted)

    def _check_resources(self, errors: list[str], record: Mapping[str, Any]) -> None:
        contract = HotpotQaExperimentContract
        resources = record.get("resources")
        if not isinstance(resources, Mapping):
            errors.append("resources 记录缺失")
        else:
            for key, wanted in {
                "n_gpus_per_node": contract.WORLD_SIZE,
                "tensor_parallel": contract.TENSOR_PARALLEL,
                "gpu_mem_util": contract.GPU_MEMORY_UTILIZATION,
                "optimizer_offload": contract.OPTIMIZER_OFFLOAD,
                "fsdp_offload_policy": contract.FSDP_OFFLOAD_POLICY,
                "vllm_plugins": "", "vllm_sleep_mode": False,
                "python_executable": contract.PYTHON_EXECUTABLE,
            }.items():
                self._expect_value(errors, f"resources.{key}", resources.get(key), wanted)
        health = record.get("health")
        if not isinstance(health, Mapping) or health.get("enabled") is not False or health.get("training_health_generation") is not False:
            errors.append("health 必须为 disabled")

    def _check_paths(self, errors: list[str], record: Mapping[str, Any], run_dir: Path) -> None:
        paths = record.get("paths")
        if not isinstance(paths, Mapping):
            errors.append("paths 记录缺失")
            return
        persistent_root = str(paths.get("persistent_root") or "")
        if (
            not persistent_root.startswith("/") or persistent_root in ("/", "/root", "/tmp")
            or persistent_root.startswith("/root/") or persistent_root.startswith("/tmp/")
        ):
            errors.append("paths.persistent_root 不是持久路径")
        recorded_run_dir = Path(str(paths.get("run_dir") or ""))
        if recorded_run_dir.resolve() != Path(run_dir).resolve():
            errors.append("paths.run_dir 与报告运行目录不一致")
        recorded_ckpt = Path(str(paths.get("ckpt_dir") or ""))
        if recorded_ckpt.resolve() != (Path(run_dir).parent / "checkpoints").resolve():
            errors.append("paths.ckpt_dir 不在对应持久布局")
        if persistent_root and recorded_ckpt.resolve().parent.parent != (Path(persistent_root).resolve() / "cygnus"):
            errors.append("paths.ckpt_dir 必须位于 persistent_root/cygnus/run_name/checkpoints")
        for key in ("model_path", "data_dir"):
            if not str(paths.get(key) or "").startswith("/"):
                errors.append(f"paths.{key} 必须是绝对路径")

    def _check_environment(self, errors: list[str], environment: Mapping[str, str], record: Mapping[str, Any]) -> None:
        training = record.get("training") if isinstance(record.get("training"), Mapping) else {}
        contract = HotpotQaExperimentContract
        expected = {
            "EXPERIMENT_MODE": record.get("experiment_mode"),
            "RUN_NAME": record.get("run_name"), "TOTAL_STEPS": training.get("total_steps"),
            "TRAIN_BATCH": training.get("train_batch"), "ROLLOUT_N": training.get("rollout_n"),
            "MINI_BATCH": training.get("mini_batch"), "MICRO_BATCH": training.get("micro_batch"),
            "MAX_PROMPT_LEN": training.get("max_prompt_len"), "MAX_RESPONSE_LEN": training.get("max_response_len"),
            "MAX_MODEL_LEN": training.get("max_model_len"), "SAVE_FREQ": training.get("save_freq"),
            "RESUME_MODE": training.get("resume_mode"), "VLLM_PLUGINS": "",
            "CYGNUS_REWARD_DOMAIN": "qa", "CYGNUS_REWARD_SHAPE": "paper",
            "CYGNUS_CONFIDENCE_SOURCE": "none", "CYGNUS_DEFERRED_SCORING": "1",
            "CYGNUS_SCORING_MAX_TOKENS": contract.SCORING_MAX_TOKENS,
            "CYGNUS_SCORING_REASK_MAX_TOKENS": contract.SCORING_REASK_MAX_TOKENS,
            "CYGNUS_SCORING_CONCURRENCY": contract.SCORING_CONCURRENCY,
            "CYGNUS_HEALTH_ENABLED": "0",
        }
        for key, wanted in expected.items():
            self._expect_value(errors, f"environment.{key}", environment.get(key), str(wanted))
        if environment.get("CYGNUS_REWARD_TAU") or environment.get("HIP_VISIBLE_DEVICES"):
            errors.append("environment 不得设置 tau 或全局 HIP_VISIBLE_DEVICES")

    def _check_overrides(self, errors: list[str], overrides_text: str, record: Mapping[str, Any]) -> None:
        lines = {line for line in overrides_text.splitlines() if line}
        training = record.get("training") if isinstance(record.get("training"), Mapping) else {}
        required = {
            "trainer.max_actor_ckpt_to_keep=1000", "trainer.del_local_ckpt_after_load=False",
            "trainer.v1.trainer_mode=colocate_async", "algorithm.rollout_correction.rollout_is=token",
            "algorithm.rollout_correction.rollout_is_threshold=2.0",
            "algorithm.rollout_correction.rollout_is_batch_normalize=false",
            "+actor_rollout_ref.rollout.enable_sleep_mode=false",
            "trainer.v1.sampler.custom_sampler.name=CygnusDeferredScoringReplayBuffer",
            f"trainer.total_training_steps={training.get('total_steps')}",
            f"trainer.save_freq={training.get('save_freq')}",
            f"trainer.resume_mode={training.get('resume_mode')}",
            f"trainer.max_actor_ckpt_to_keep={training.get('max_actor_ckpt_to_keep')}",
        }
        missing = sorted(required - lines)
        if missing:
            errors.append("recipe_overrides.txt 缺少关键覆盖: " + ", ".join(missing))

    def _expect_value(self, errors: list[str], name: str, actual: Any, expected: Any) -> None:
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"{name}: 实际 {actual!r}，期望 {expected!r}")


@dataclass(frozen=True)
class HotpotQaWeightEvidenceIssue:
    """One malformed or contradictory weight-version observation."""

    message: str
    missing: bool = False


class HotpotQaDeferredWeightPolicy:
    """Proves sampled rollouts use pre-update policy version trainer step - 1."""

    def validate(
        self, payload: Mapping[str, Any], expected_steps: int
    ) -> tuple[HotpotQaWeightEvidenceIssue, ...]:
        issues: list[HotpotQaWeightEvidenceIssue] = []
        raw_steps = payload.get("trainer_steps")
        if not isinstance(raw_steps, list) or any(
            isinstance(step, bool) or not isinstance(step, int) for step in raw_steps
        ):
            return (HotpotQaWeightEvidenceIssue("trainer_steps 含非整数"),)
        for key in ("solve_weight_steps", "scoring_weight_steps", "weight_step_pairs"):
            self._counts(payload.get(key), key, issues)
        for label in self._labels(payload.get("weight_step_pairs"), "weight_step_pairs", issues):
            solve, separator, scoring = label.partition("->")
            if not separator or not solve.isdigit() or not scoring.isdigit():
                issues.append(HotpotQaWeightEvidenceIssue(f"weight_step_pair {label!r} 无法解析"))
            elif int(scoring) < int(solve):
                issues.append(HotpotQaWeightEvidenceIssue(f"生成版本晚于 scoring 版本: {label}"))
        by_step = payload.get("by_step")
        if not isinstance(by_step, Mapping):
            issues.append(HotpotQaWeightEvidenceIssue("by_step 缺失", missing=True))
            return tuple(issues)
        for step in range(1, expected_steps + 1):
            raw = by_step.get(str(step))
            if not isinstance(raw, Mapping):
                continue
            for key in ("scoring_weight_steps", "reask_weight_steps"):
                versions = raw.get(key)
                if versions is None and key == "reask_weight_steps":
                    if self._reask_occurred(payload, raw):
                        issues.append(HotpotQaWeightEvidenceIssue(
                            f"step {step} 缺少 reask_weight_steps", missing=True
                        ))
                    continue
                if key == "reask_weight_steps":
                    declared = raw.get("reask_count")
                    if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
                        issues.append(HotpotQaWeightEvidenceIssue(
                            f"step {step} reask_count 必须是非负整数"
                        ))
                    elif declared != sum(
                        count for count in versions.values()
                        if isinstance(count, int) and not isinstance(count, bool)
                    ):
                        issues.append(HotpotQaWeightEvidenceIssue(
                            f"step {step} reask_count 与权重版本计数不一致"
                        ))
                for version in self._labels(versions, f"by_step.{step}.{key}", issues):
                    if version != str(step - 1):
                        issues.append(HotpotQaWeightEvidenceIssue(
                            f"deferred step {step} {key}={version!r}，"
                            f"应为当前 trainer policy {step - 1}"
                        ))
        self._consistency(payload, by_step, issues)
        self._gaps(payload.get("version_gap_generation_to_scoring"), issues)
        newer = payload.get("rollouts_scored_after_generation_version")
        if isinstance(newer, bool) or not isinstance(newer, int) or newer < 0:
            issues.append(HotpotQaWeightEvidenceIssue(
                "rollouts_scored_after_generation_version 必须是非负整数"
            ))
        return tuple(issues)

    def _counts(self, raw: Any, name: str, issues: list[HotpotQaWeightEvidenceIssue]) -> None:
        if not isinstance(raw, Mapping) or not raw:
            issues.append(HotpotQaWeightEvidenceIssue(f"{name} 为空或缺失", missing=True))
            return
        for count in raw.values():
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                issues.append(HotpotQaWeightEvidenceIssue(f"{name} 计数必须为正整数"))

    def _labels(self, raw: Any, name: str, issues: list[HotpotQaWeightEvidenceIssue]) -> tuple[str, ...]:
        if not isinstance(raw, Mapping):
            issues.append(HotpotQaWeightEvidenceIssue(f"{name} 不是映射"))
            return ()
        return tuple(str(key) for key in raw)

    def _consistency(
        self,
        payload: Mapping[str, Any],
        by_step: Mapping[str, Any],
        issues: list[HotpotQaWeightEvidenceIssue],
    ) -> None:
        global_scoring = payload.get("scoring_weight_steps")
        step_scoring: dict[str, int] = {}
        step_reask: dict[str, int] = {}
        for raw in by_step.values():
            if not isinstance(raw, Mapping):
                continue
            for key, target in (
                ("scoring_weight_steps", step_scoring),
                ("reask_weight_steps", step_reask),
            ):
                counts = raw.get(key)
                if not isinstance(counts, Mapping):
                    continue
                for version, count in counts.items():
                    if isinstance(count, int) and not isinstance(count, bool):
                        label = str(version)
                        target[label] = target.get(label, 0) + count
        if isinstance(global_scoring, Mapping) and step_scoring != dict(global_scoring):
            issues.append(HotpotQaWeightEvidenceIssue(
                "scoring_weight_steps 全局与逐步计数不一致"
            ))
        if any(step_reask.values()):
            global_reask = payload.get("reask_weight_steps")
            if global_reask is not None and global_reask != step_reask:
                issues.append(HotpotQaWeightEvidenceIssue(
                    "reask_weight_steps 全局与逐步计数不一致"
                ))
        pairs = payload.get("weight_step_pairs")
        if isinstance(pairs, Mapping):
            pair_scoring: dict[str, int] = {}
            for label, count in pairs.items():
                _, separator, scoring = str(label).partition("->")
                if separator and scoring.isdigit() and isinstance(count, int) and not isinstance(count, bool):
                    pair_scoring[scoring] = pair_scoring.get(scoring, 0) + count
            if isinstance(global_scoring, Mapping) and pair_scoring != dict(global_scoring):
                issues.append(HotpotQaWeightEvidenceIssue(
                    "weight_step_pairs 与 scoring_weight_steps 计数不一致"
                ))
        n = payload.get("n")
        if isinstance(n, int) and not isinstance(n, bool) and isinstance(global_scoring, Mapping):
            successful = sum(
                count for count in global_scoring.values()
                if isinstance(count, int) and not isinstance(count, bool)
            )
            if successful > n:
                issues.append(HotpotQaWeightEvidenceIssue(
                    "scoring 计数超过 rollout 总数"
                ))

    def _gaps(self, raw: Any, issues: list[HotpotQaWeightEvidenceIssue]) -> None:
        if not isinstance(raw, Mapping):
            issues.append(HotpotQaWeightEvidenceIssue("version gap 统计缺失"))
            return
        for key in ("min", "max", "mean"):
            value = raw.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                issues.append(HotpotQaWeightEvidenceIssue(f"version gap {key} 非数值"))
            elif key in ("min", "max") and value < 0:
                issues.append(HotpotQaWeightEvidenceIssue("scoring 早于 rollout 生成版本"))

    def _reask_occurred(
        self, payload: Mapping[str, Any], step: Mapping[str, Any]
    ) -> bool:
        if "reask_count" in step:
            declared = step.get("reask_count")
            return not isinstance(declared, int) or isinstance(declared, bool) or declared > 0
        statuses = payload.get("kernel_parse_status_counts")
        return isinstance(statuses, Mapping) and any(
            status in {"reasked_success", "imputed"} and count
            for status, count in statuses.items()
        )


@dataclass(frozen=True)
class HotpotQaDeviceObservation:
    successful_samples: int
    complete_eight_card_samples: int
    observed_cards: tuple[int, ...]
    failure_count: int
    unterminated_samples: int = 0


class HotpotQaDeviceContract:
    """Parses hy-smi text into evidence for the fixed eight-card assignment."""

    def observe(self, text: str) -> HotpotQaDeviceObservation:
        header = re.compile(r"^=== .* title=device_sample .*exit_code=(-?\d+) ===$", re.MULTILINE)
        footer = re.compile(r"^=== .* end_device_sample ===$", re.MULTILINE)
        failure = re.compile(r"^=== .* title=device_sample_failure .* ===$", re.MULTILINE)
        cards = re.compile(r"(?:HCU|GPU|DCU)\[?(\d+)\]?")
        matches = list(header.finditer(text))
        endings = list(footer.finditer(text))
        successful: list[str] = []
        unterminated = 0
        for index, match in enumerate(matches):
            stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            body = text[match.start():stop]
            if not any(match.start() < end.start() < stop for end in endings):
                unterminated += 1
            if int(match.group(1)) == 0:
                successful.append(body)
        observed = [{int(value) for value in cards.findall(sample)} for sample in successful]
        union = set().union(*observed) if observed else set()
        return HotpotQaDeviceObservation(
            successful_samples=len(successful),
            complete_eight_card_samples=sum(card_set == set(range(8)) for card_set in observed),
            observed_cards=tuple(sorted(union)),
            failure_count=len(failure.findall(text)) + sum(int(match.group(1)) != 0 for match in matches),
            unterminated_samples=unterminated,
        )


@dataclass(frozen=True)
class HotpotQaFullRunBinding:
    """The final recoverable checkpoint belonging to one full run."""

    run_dir: Path
    run_name: str
    ckpt_dir: Path
    checkpoint_step: int


class HotpotQaFullRunPolicy:
    """Binds held-out evaluation to a complete run and its final checkpoint."""

    def bind(
        self, run_dir: Path, environment: Mapping[str, str]
    ) -> HotpotQaFullRunBinding:
        if environment.get("EXPERIMENT_MODE") != "full":
            raise ValueError(
                "held-out evaluation requires a complete HotPotQA full training run"
            )
        try:
            step = int(str(environment.get("TOTAL_STEPS", "0")).strip())
        except ValueError as error:
            raise ValueError("HotPotQA launch has an invalid TOTAL_STEPS") from error
        expected = HotpotQaLaunchPolicy().profile("full").total_steps
        if step != expected:
            raise ValueError(f"held-out evaluation requires the final step {expected}")
        run_name = str(environment.get("RUN_NAME", "")).strip()
        if not run_name.startswith("hotpotqa-full-"):
            raise ValueError(f"invalid HotPotQA full run name: {run_name!r}")
        raw_checkpoint = str(environment.get("CKPT_DIR", "")).strip()
        if not raw_checkpoint:
            raise ValueError("HotPotQA full launch is missing checkpoint root")
        checkpoint = Path(raw_checkpoint).expanduser().resolve()
        expected_checkpoint = (Path(run_dir).parent / "checkpoints").resolve()
        if checkpoint != expected_checkpoint:
            raise ValueError(
                "HotPotQA checkpoint root does not belong to this run: "
                f"{checkpoint} (expected {expected_checkpoint})"
            )
        return HotpotQaFullRunBinding(
            Path(run_dir), run_name, checkpoint, step
        )
