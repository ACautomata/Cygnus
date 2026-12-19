"""HotPotQA-Modified run report built directly on the evaluation kernel.

The report distinguishes five independent sections: local launch contract,
smoke channel, full training delivery, checkpoint integrity, and held-out
evaluation. It never calls the Math 234-step / 24-health-point / eight-dataset
acceptance evaluator. Missing artifacts stay INCOMPLETE; failed runs are FAIL;
no trend extrapolation or quality claim is made from incomplete evidence.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from cygnus.adapters.hotpot_qa_data import HotpotQaInputContract
from cygnus.adapters.hotpotqa_evaluation import HotpotQaHeldOutContract
from cygnus.adapters.judge import ExactMatchJudge
from cygnus.adapters.hotpotqa_launch import (
    DEFAULT_PYTHON_EXECUTABLE,
    DEFAULT_SCORING_CONCURRENCY,
    DEFAULT_SCORING_MAX_TOKENS,
    DEFAULT_SCORING_REASK_MAX_TOKENS,
    FIXED_FSDP_OFFLOAD_POLICY,
    FIXED_GPU_MEM_UTIL,
    FIXED_OPTIMIZER_OFFLOAD,
    FIXED_REWARD_NUM_WORKERS,
    FIXED_TENSOR_PARALLEL,
    LOAD_CONTENTS,
    MIN_SCORING_CONTEXT,
    SAVE_CONTENTS,
)
from cygnus.evaluation.criteria import (
    CriterionResult,
    CriterionStatus,
    CriterionStatusPolicy,
)
from cygnus.reward.calibration import Calibrator
from cygnus.reward.policy import DomainPolicyCatalog
from cygnus.reward.rules import AnswerExtractor
from cygnus.hotpotqa.model import (
    HotpotQaCheckpointContract,
    HotpotQaExperimentContract,
    HotpotQaLaunchPolicy,
    HotpotQaFrozenRecordPolicy,
    HotpotQaDeferredWeightPolicy,
    HotpotQaDeviceContract,
)

SECTION_LOCAL_CONTRACT = "local_contract"
SECTION_SMOKE_CHANNEL = "smoke_channel"
SECTION_FULL_TRAINING = "full_training"
SECTION_CHECKPOINT_INTEGRITY = "checkpoint_integrity"
SECTION_HELD_OUT_EVALUATION = "held_out_evaluation"
SECTION_TITLES = {
    SECTION_LOCAL_CONTRACT: "本地合同",
    SECTION_SMOKE_CHANNEL: "smoke 通道",
    SECTION_FULL_TRAINING: "full 训练",
    SECTION_CHECKPOINT_INTEGRITY: "checkpoint 完整性",
    SECTION_HELD_OUT_EVALUATION: "held-out 评测",
}
SCOPE_NOTES = (
    "Big-Math 历史结果（234 步、八集评测、总体 FAIL、最低 AUROC 约 0.5498）属于另一任务，不能继承为 HotPotQA 的成功或失败结论。",
    "HotPotQA-Modified 的任务是 QA rubric 与 normalized exact match，与 Math 判分协议不同。",
    "异步 colocate_async 训练使用 token TIS 近似且没有同栈对照组，结论范围仅限本运行交付证据。",
    "full 的“训练交付 PASS”只表示完整步数、有效更新、奖励证据、可恢复 checkpoint 和产物齐全，不代表准确率、校准或相对基线的方法主张成立。",
)
FULL_STEPS = HotpotQaLaunchPolicy().profile("full").total_steps
SMOKE_STEPS = HotpotQaLaunchPolicy().profile("smoke").total_steps
FULL_SAVE_FREQ = HotpotQaLaunchPolicy().profile("full").save_frequency
SMOKE_SAVE_FREQ = HotpotQaLaunchPolicy().profile("smoke").save_frequency
FULL_SAVE_STEPS = HotpotQaLaunchPolicy().experiment.scale("full").save_steps
SMOKE_SAVE_STEPS = HotpotQaLaunchPolicy().experiment.scale("smoke").save_steps
HELD_OUT_DATASET = "HotPotQA-Modified"
HELD_OUT_COUNT = HotpotQaInputContract.TEST_COUNT
HELD_OUT_EXPECTED_MODEL = "rubric-rlcr"
MISSING_ARTIFACT_TEXT = "产物缺失"


class HotpotQaArtifactReader:
    """Reads one run directory without importing the training stack."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)

    def exists(self, relative: str) -> bool:
        return (self.run_dir / relative).is_file()

    def read_text(self, relative: str) -> str:
        path = self.run_dir / relative
        if not path.is_file():
            raise FileNotFoundError(str(path))
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"{path}: 无法读取: {error}") from error

    def read_json(self, relative: str) -> dict[str, Any]:
        text = self.read_text(relative)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{self.run_dir / relative}: JSON 无法解析: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise ValueError(f"{self.run_dir / relative}: 需要 JSON 对象")
        return payload

    def read_jsonl(self, relative: str) -> list[dict[str, Any]]:
        text = self.read_text(relative)
        records: list[dict[str, Any]] = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{self.run_dir / relative}:{number}: JSON 无法解析: {error}"
                ) from error
            if not isinstance(payload, dict):
                raise ValueError(
                    f"{self.run_dir / relative}:{number}: 需要 JSON 对象"
                )
            records.append(payload)
        return records

    def environment(self) -> dict[str, str]:
        path = self.run_dir / "launch_env.txt"
        if not path.is_file():
            return {}
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return {}
        values: dict[str, str] = {}
        for line in text.splitlines():
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key] = value
        return values

    def exit_code(self) -> int | None:
        path = self.run_dir / "exit_code"
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"{path}: exit_code 为空")
        try:
            return int(text)
        except ValueError as error:
            raise ValueError(f"{path}: exit_code 不是整数: {text!r}") from error

    def modified_at(self, relative: str) -> str | None:
        path = self.run_dir / relative
        if not path.is_file():
            return None
        moment = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        return moment.isoformat()


@dataclass(frozen=True)
class HotpotQaRunIdentity:
    """Identity and lifecycle metadata shown at the top of one report."""

    run_name: str
    experiment_mode: str
    instance: str
    resources: dict[str, Any]
    start_state: str
    end_state: str
    started_at: str | None
    finished_at: str | None
    persistent_paths: dict[str, str]


class HotpotQaRunIdentityReader:
    """Derives report identity from frozen launch artifacts and exit state."""

    def read(self, reader: HotpotQaArtifactReader) -> HotpotQaRunIdentity:
        record: dict[str, Any] = {}
        if reader.exists("launch_record.json"):
            try:
                record = reader.read_json("launch_record.json")
            except ValueError:
                record = {}
        environment = reader.environment()
        paths = record.get("paths")
        path_values = paths if isinstance(paths, Mapping) else {}
        run_dir = reader.run_dir
        ckpt_dir = str(
            path_values.get("ckpt_dir")
            or environment.get("CKPT_DIR")
            or run_dir.parent / "checkpoints"
        )
        persistent_root = str(
            path_values.get("persistent_root")
            or environment.get("PERSISTENT_ROOT")
            or Path(ckpt_dir).parent.parent
        )
        persistent_paths = {
            "run_dir": str(run_dir),
            "ckpt_dir": ckpt_dir,
            "persistent_root": persistent_root,
            "model_path": str(
                path_values.get("model_path")
                or environment.get("MODEL_PATH")
                or ""
            ),
            "data_dir": str(
                path_values.get("data_dir") or environment.get("DATA_DIR") or ""
            ),
            "diag_dir": str(
                path_values.get("diag_dir")
                or environment.get("DIAG_DIR")
                or run_dir / "reward_diagnostics"
            ),
            "placeholder_diag_dir": str(
                path_values.get("placeholder_diag_dir")
                or environment.get("PLACEHOLDER_DIAG_DIR")
                or run_dir / "reward_diagnostics_rollout"
            ),
            "evidence_dir": str(
                path_values.get("evidence_dir")
                or environment.get("EVIDENCE_DIR")
                or run_dir / "deferred_scoring"
            ),
        }
        run_name = str(
            record.get("run_name")
            or environment.get("RUN_NAME")
            or (run_dir.parent.name if run_dir.name == "runs" else run_dir.name)
        )
        experiment_mode = str(
            record.get("experiment_mode")
            or environment.get("EXPERIMENT_MODE")
            or "unknown"
        )
        instance = str(
            record.get("instance") or environment.get("INSTANCE_NAME") or "unknown"
        )
        resources = record.get("resources")
        resource_values = dict(resources) if isinstance(resources, Mapping) else {}
        start_state = (
            "prepared"
            if reader.exists("launch_record.json")
            else "missing_launch_record"
        )
        try:
            exit_code = reader.exit_code()
        except ValueError:
            exit_code = None
            end_state = "invalid_exit_code"
        else:
            if exit_code is None:
                end_state = "not_finished"
            elif exit_code == 0:
                end_state = "succeeded"
            else:
                end_state = f"failed_exit_{exit_code}"
        return HotpotQaRunIdentity(
            run_name=run_name,
            experiment_mode=experiment_mode,
            instance=instance,
            resources=resource_values,
            start_state=start_state,
            end_state=end_state,
            started_at=reader.modified_at("launch_record.json"),
            finished_at=reader.modified_at("exit_code"),
            persistent_paths=persistent_paths,
        )


@dataclass(frozen=True)
class HotpotQaSection:
    """One named report section with evidence and machine-readable details."""

    result: CriterionResult
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {**self.result.as_dict(), "details": self.details}


@dataclass(frozen=True)
class HotpotQaComponent:
    """One component verdict merged into a section."""

    status: CriterionStatus
    evidence: str
    details: dict[str, Any] = field(default_factory=dict)


class HotpotQaLocalContractAuditor:
    """Audits the frozen launch record, environment, overrides, and script."""

    def __init__(self) -> None:
        self.contract = HotpotQaFrozenRecordPolicy()

    def evaluate(self, reader: HotpotQaArtifactReader) -> HotpotQaSection:
        title = SECTION_TITLES[SECTION_LOCAL_CONTRACT]
        missing = [
            relative
            for relative in (
                "launch_record.json",
                "launch_env.txt",
                "recipe_overrides.txt",
                "launch.sh",
            )
            if not reader.exists(relative)
        ]
        if missing:
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: {', '.join(missing)}",
                {"missing_artifacts": missing},
            )
        try:
            record = reader.read_json("launch_record.json")
            environment = reader.environment()
            overrides_text = reader.read_text("recipe_overrides.txt")
            script_text = reader.read_text("launch.sh")
        except (FileNotFoundError, ValueError) as error:
            return self._section(
                CriterionStatus.FAIL, f"冻结启动产物无法读取: {error}", {}
            )
        if not script_text.strip():
            return self._section(
                CriterionStatus.FAIL, "launch.sh 为空", {}
            )
        if not environment:
            return self._section(
                CriterionStatus.FAIL, "launch_env.txt 为空", {}
            )
        errors = self.contract.errors(
            record, environment, overrides_text, reader.run_dir
        )
        if errors:
            return self._section(
                CriterionStatus.FAIL,
                "冻结记录不符合 HotPotQA 合同: " + "; ".join(errors[:8]),
                {"errors": errors},
            )
        mode = str(record.get("experiment_mode"))
        return self._section(
            CriterionStatus.PASS,
            f"本地合同 PASS：{mode} 运行名、源码 revision、配方与环境覆盖、"
            "QA exact-match、deferred scoring、异步 TIS 与 8 卡资源记录一致。",
            {
                "experiment_mode": mode,
                "run_name": record.get("run_name"),
                "source_revision": record.get("source_revision"),
            },
        )

    def _section(
        self, status: CriterionStatus, evidence: str, details: dict[str, Any]
    ) -> HotpotQaSection:
        return HotpotQaSection(
            CriterionResult(
                SECTION_LOCAL_CONTRACT,
                SECTION_TITLES[SECTION_LOCAL_CONTRACT],
                status,
                evidence,
            ),
            details,
        )


class HotpotQaTrainingMetricsAuditor:
    """Audits the per-step training metrics and rollout-correction evidence."""

    REQUIRED_FIELDS = (
        "training/global_step",
        "critic/rewards/mean",
        "critic/score/mean",
        "actor/loss",
        "actor/grad_norm",
    )
    ROLLOUT_CORR_FIELDS = (
        "rollout_corr/rollout_is_mean",
        "rollout_corr/rollout_is_eff_sample_size",
        "rollout_corr/rollout_is_max",
        "rollout_corr/rollout_is_min",
        "rollout_corr/kl",
    )

    def check(
        self, reader: HotpotQaArtifactReader, expected_steps: int
    ) -> HotpotQaComponent:
        try:
            records = reader.read_jsonl("metrics.jsonl")
        except FileNotFoundError:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE, "产物缺失: metrics.jsonl", {}
            )
        except ValueError as error:
            return HotpotQaComponent(
                CriterionStatus.FAIL, f"metrics.jsonl 损坏: {error}", {}
            )
        fail_reasons: list[str] = []
        incomplete_reasons: list[str] = []
        by_step: dict[int, Mapping[str, Any]] = {}
        for position, record in enumerate(records):
            raw_step = record.get("step")
            if isinstance(raw_step, bool) or not isinstance(raw_step, int):
                fail_reasons.append(f"metrics 第 {position + 1} 行缺少整数 step")
                continue
            if raw_step in by_step:
                fail_reasons.append(f"训练 step 重复: {raw_step}")
                continue
            by_step[raw_step] = record
        expected = set(range(1, expected_steps + 1))
        unexpected = sorted(set(by_step) - expected)
        if unexpected:
            fail_reasons.append(f"出现意外训练 step: {unexpected[:5]}")
        missing_steps = sorted(expected - set(by_step))
        if missing_steps:
            incomplete_reasons.append(
                f"训练指标仅有 {len(expected & set(by_step))}/{expected_steps} 步；"
                f"缺少 {missing_steps[:5]}"
            )
        gradients: list[float] = []
        reward_values: list[float] = []
        for step in sorted(expected & set(by_step)):
            record = by_step[step]
            data = record.get("data")
            if not isinstance(data, Mapping):
                incomplete_reasons.append(f"step {step} 缺少 data")
                continue
            for field in self.REQUIRED_FIELDS + self.ROLLOUT_CORR_FIELDS:
                if field not in data or data[field] is None:
                    incomplete_reasons.append(f"step {step} 缺少 {field}")
                    continue
                if not self._finite(data[field]):
                    fail_reasons.append(f"step {step} {field} 非有限值")
                    continue
                if field == "actor/grad_norm":
                    gradient = float(data[field])
                    gradients.append(gradient)
                    if gradient <= 0.0:
                        fail_reasons.append(
                            f"step {step} actor/grad_norm 非正: {gradient}"
                        )
                if field == "critic/rewards/mean":
                    reward_values.append(float(data[field]))
            global_step = data.get("training/global_step")
            if global_step != step:
                fail_reasons.append(
                    f"step {step} training/global_step={global_step!r} 不一致"
                )
        details = {
            "steps_logged": len(by_step),
            "expected_steps": expected_steps,
            "first_step": min(by_step) if by_step else None,
            "last_step": max(by_step) if by_step else None,
            "gradient_norm_min": min(gradients) if gradients else None,
            "gradient_norm_max": max(gradients) if gradients else None,
            "reward_mean_last": reward_values[-1] if reward_values else None,
            "rollout_corr_fields": list(self.ROLLOUT_CORR_FIELDS),
        }
        if fail_reasons:
            return HotpotQaComponent(
                CriterionStatus.FAIL,
                "训练指标无效: " + "; ".join(fail_reasons[:6]),
                details,
            )
        if incomplete_reasons:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                "训练指标不完整: " + "; ".join(incomplete_reasons[:6]),
                details,
            )
        return HotpotQaComponent(
            CriterionStatus.PASS,
            f"{expected_steps} 步训练指标、非零梯度与 rollout_corr 指标完整。",
            details,
        )

    def _finite(self, value: object) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return math.isfinite(float(value))


class HotpotQaDeferredEvidenceAuditor:
    """Audits reward diagnostics, scoring costs, and deferred weight evidence."""

    DEFERRED_REQUIRED_KEYS = (
        "n",
        "groups",
        "trainer_steps",
        "solve_weight_steps",
        "scoring_weight_steps",
        "weight_step_pairs",
        "rollouts_scored_after_generation_version",
        "solve_staleness_versions",
        "version_gap_generation_to_scoring",
        "kernel_parse_status_counts",
        "scoring_parse_status_counts",
        "scoring_elapsed_sum_s",
        "by_step",
    )

    def check(
        self, reader: HotpotQaArtifactReader, expected_steps: int
    ) -> HotpotQaComponent:
        fail_reasons: list[str] = []
        incomplete_reasons: list[str] = []
        details: dict[str, Any] = {}
        self._check_reward_summary(
            reader, expected_steps, fail_reasons, incomplete_reasons, details
        )
        self._check_scoring_costs(
            reader, expected_steps, fail_reasons, incomplete_reasons, details
        )
        self._check_deferred(
            reader, expected_steps, fail_reasons, incomplete_reasons, details
        )
        if fail_reasons:
            return HotpotQaComponent(
                CriterionStatus.FAIL,
                "deferred 奖励证据无效: " + "; ".join(fail_reasons[:6]),
                details,
            )
        if incomplete_reasons:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                "deferred 奖励证据不完整: " + "; ".join(incomplete_reasons[:6]),
                details,
            )
        return HotpotQaComponent(
            CriterionStatus.PASS,
            f"{expected_steps} 步 QA deferred 奖励诊断、scoring 成本与权重版本证据完整。",
            details,
        )

    def _check_reward_summary(
        self,
        reader: HotpotQaArtifactReader,
        expected_steps: int,
        fail_reasons: list[str],
        incomplete_reasons: list[str],
        details: dict[str, Any],
    ) -> None:
        try:
            payload = reader.read_json("reward_summary.json")
        except FileNotFoundError:
            incomplete_reasons.append("缺少 reward_summary.json")
            return
        except ValueError as error:
            fail_reasons.append(f"reward_summary.json 损坏: {error}")
            return
        if payload.get("reward_shape") != "paper":
            fail_reasons.append(
                f"reward_shape={payload.get('reward_shape')!r}，应为 'paper'"
            )
        if payload.get("reward_tau") is not None:
            fail_reasons.append(f"reward_tau 应为 null，实际 {payload.get('reward_tau')!r}")
        n = payload.get("n")
        groups = payload.get("groups")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            incomplete_reasons.append("奖励诊断为空中（n=0 或缺失）")
        if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
            incomplete_reasons.append("奖励诊断缺少 group（groups=0 或缺失）")
        by_step = payload.get("by_step")
        if not isinstance(by_step, Mapping):
            incomplete_reasons.append("reward_summary.json 缺少 by_step")
        else:
            covered = {str(step) for step in range(1, expected_steps + 1)}
            missing = sorted(
                step
                for step, key in enumerate(covered, start=1)
                if key not in by_step
            )
            if missing:
                incomplete_reasons.append(
                    f"奖励诊断缺少训练 step {missing[:5]}"
                )
        details.update(
            {
                "reward_n": n,
                "reward_groups": groups,
                "reward_shape": payload.get("reward_shape"),
                "reward_tau": payload.get("reward_tau"),
            }
        )

    def _check_scoring_costs(
        self,
        reader: HotpotQaArtifactReader,
        expected_steps: int,
        fail_reasons: list[str],
        incomplete_reasons: list[str],
        details: dict[str, Any],
    ) -> None:
        try:
            payload = reader.read_json("scoring_costs.json")
        except FileNotFoundError:
            incomplete_reasons.append("缺少 scoring_costs.json")
            return
        except ValueError as error:
            fail_reasons.append(f"scoring_costs.json 损坏: {error}")
            return
        steps = payload.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int):
            fail_reasons.append("scoring_costs.json 缺少整数 steps")
        elif steps < expected_steps:
            incomplete_reasons.append(
                f"scoring 成本只覆盖 {steps}/{expected_steps} 步"
            )
        elif steps > expected_steps:
            fail_reasons.append(
                f"scoring 成本步数 {steps} 超过训练步数 {expected_steps}"
            )
        if not isinstance(payload.get("by_step"), Mapping):
            incomplete_reasons.append("scoring_costs.json 缺少 by_step")
        if not isinstance(payload.get("overall"), Mapping):
            incomplete_reasons.append("scoring_costs.json 缺少 overall")
        details["scoring_cost_steps"] = steps

    def _check_deferred(
        self,
        reader: HotpotQaArtifactReader,
        expected_steps: int,
        fail_reasons: list[str],
        incomplete_reasons: list[str],
        details: dict[str, Any],
    ) -> None:
        try:
            payload = reader.read_json("deferred_scoring_summary.json")
        except FileNotFoundError:
            incomplete_reasons.append("缺少 deferred_scoring_summary.json")
            return
        except ValueError as error:
            fail_reasons.append(f"deferred_scoring_summary.json 损坏: {error}")
            return
        missing_keys = [
            key for key in self.DEFERRED_REQUIRED_KEYS if key not in payload
        ]
        if missing_keys:
            incomplete_reasons.append(
                "deferred 证据缺少字段: " + ", ".join(missing_keys)
            )
            return
        n = payload.get("n")
        groups = payload.get("groups")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            incomplete_reasons.append("deferred 证据为空中（n=0 或缺失）")
        if not isinstance(groups, int) or isinstance(groups, bool) or groups <= 0:
            incomplete_reasons.append("deferred 证据缺少 group")
        raw_trainer_steps = payload.get("trainer_steps")
        trainer_steps: set[int] = set()
        if not isinstance(raw_trainer_steps, list):
            fail_reasons.append("deferred trainer_steps 不是列表")
        else:
            for value in raw_trainer_steps:
                if isinstance(value, bool) or not isinstance(value, int):
                    fail_reasons.append("deferred trainer_steps 含非整数")
                    break
                trainer_steps.add(value)
            expected = set(range(1, expected_steps + 1))
            missing_steps = sorted(expected - trainer_steps)
            unexpected_steps = sorted(trainer_steps - expected)
            if missing_steps:
                incomplete_reasons.append(
                    f"deferred 证据缺少训练 step {missing_steps[:5]}"
                )
            if unexpected_steps:
                fail_reasons.append(
                    f"deferred 证据出现额外 step {unexpected_steps[:5]}"
                )
        for key in ("scoring_weight_steps", "weight_step_pairs"):
            value = payload.get(key)
            if not isinstance(value, Mapping) or not value:
                incomplete_reasons.append(f"deferred {key} 为空或缺失")
        by_step = payload.get("by_step")
        if not isinstance(by_step, Mapping):
            incomplete_reasons.append("deferred by_step 缺失")
        else:
            expected_keys = {str(step) for step in range(1, expected_steps + 1)}
            missing_by_step = sorted(expected_keys - set(by_step))
            if missing_by_step:
                incomplete_reasons.append(
                    f"deferred by_step 缺少 step {missing_by_step[:5]}"
                )
        for issue in HotpotQaDeferredWeightPolicy().validate(payload, expected_steps):
            target = incomplete_reasons if issue.missing else fail_reasons
            target.append(issue.message)
        details.update(
            {
                "deferred_n": n,
                "deferred_groups": groups,
                "deferred_trainer_steps": len(trainer_steps),
                "weight_step_pairs": len(payload.get("weight_step_pairs") or {}),
                "scoring_weight_steps": len(payload.get("scoring_weight_steps") or {}),
                "rollouts_scored_after_generation_version": payload.get(
                    "rollouts_scored_after_generation_version"
                ),
                "scoring_parse_status_counts": payload.get(
                    "scoring_parse_status_counts"
                ),
            }
        )


class HotpotQaCheckpointAuditor:
    """Audits actor, optimizer, scheduler, dataloader, and latest marker."""

    WORLD_SIZE = HotpotQaExperimentContract.WORLD_SIZE

    def evaluate(
        self,
        reader: HotpotQaArtifactReader,
        run_dir: Path,
        mode: str,
    ) -> HotpotQaSection:
        title = SECTION_TITLES[SECTION_CHECKPOINT_INTEGRITY]
        if mode not in ("full", "smoke"):
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: 无法确定 full/smoke 运行模式",
                {},
            )
        total = FULL_STEPS if mode == "full" else SMOKE_STEPS
        expected_steps = (
            list(FULL_SAVE_STEPS) if mode == "full" else list(SMOKE_SAVE_STEPS)
        )
        environment = reader.environment()
        record: dict[str, Any] = {}
        if reader.exists("launch_record.json"):
            try:
                record = reader.read_json("launch_record.json")
            except ValueError:
                record = {}
        record_paths = record.get("paths")
        path_values = record_paths if isinstance(record_paths, Mapping) else {}
        ckpt_dir = Path(
            str(
                path_values.get("ckpt_dir")
                or environment.get("CKPT_DIR")
                or Path(run_dir).parent / "checkpoints"
            )
        )
        details: dict[str, Any] = {
            "ckpt_dir": str(ckpt_dir),
            "final_step": total,
            "expected_steps": expected_steps,
            "present_steps": [],
            "missing_steps": [],
            "missing_files": [],
            "latest_iteration": None,
        }
        try:
            exit_code = reader.exit_code()
        except ValueError as error:
            return self._section(CriterionStatus.FAIL, str(error), details)
        if exit_code is not None and exit_code != 0:
            return self._section(
                CriterionStatus.FAIL,
                f"运行失败: exit_code={exit_code}，checkpoint 不能视为可恢复交付。",
                details,
            )
        if exit_code is None:
            details["missing_files"].append("exit_code")
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: exit_code 缺失，训练可能尚未完成",
                details,
            )
        if not ckpt_dir.is_dir():
            details["missing_steps"] = expected_steps
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: checkpoint 目录 {ckpt_dir} 不存在",
                details,
            )
        missing_steps: list[int] = []
        missing_files: list[str] = []
        present_steps: list[int] = []
        for step in expected_steps:
            step_dir = ckpt_dir / f"global_step_{step}"
            if not step_dir.is_dir():
                missing_steps.append(step)
                continue
            step_missing = self._missing_step_files(step_dir)
            if step_missing:
                missing_steps.append(step)
                missing_files.extend(step_missing)
            else:
                present_steps.append(step)
        latest_path = ckpt_dir / "latest_checkpointed_iteration.txt"
        latest_value: int | None = None
        latest_error: str | None = None
        if not latest_path.is_file():
            missing_files.append(str(latest_path.name))
        else:
            try:
                latest_text = latest_path.read_text(encoding="utf-8").strip()
                latest_value = int(latest_text)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                latest_error = f"latest_checkpointed_iteration.txt 无法解析: {error}"
        details.update(
            {
                "present_steps": present_steps,
                "missing_steps": sorted(set(missing_steps)),
                "missing_files": missing_files,
                "latest_iteration": latest_value,
            }
        )
        if latest_error:
            return self._section(CriterionStatus.FAIL, latest_error, details)
        if latest_value is not None and latest_value != total:
            return self._section(
                CriterionStatus.FAIL,
                f"latest_checkpointed_iteration={latest_value}，最终应绑定 step {total}。",
                details,
            )
        if missing_steps or missing_files:
            focus = (
                f"最终 step {total} checkpoint 缺失"
                if total in missing_steps
                else f"checkpoint 文件不完整（缺失 step {sorted(set(missing_steps))[:5]}）"
            )
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: {focus}; 缺失文件 {len(missing_files)} 个",
                details,
            )
        return self._section(
            CriterionStatus.PASS,
            f"checkpoint 完整性 PASS：最终 global_step_{total} 及全部 "
            f"{len(expected_steps)} 个保存步包含 actor/optimizer/scheduler extra "
            "state、dataloader data.pt、HF 配置与 latest marker。",
            details,
        )

    def _missing_step_files(self, step_dir: Path) -> list[str]:
        required = [
            step_dir / relative
            for relative in HotpotQaCheckpointContract().required_step_files(1)
        ]
        return [
            str(path)
            for path in required
            if not path.is_file() or path.stat().st_size == 0
        ]

    def _section(
        self,
        status: CriterionStatus,
        evidence: str,
        details: dict[str, Any],
    ) -> HotpotQaSection:
        return HotpotQaSection(
            CriterionResult(
                SECTION_CHECKPOINT_INTEGRITY,
                SECTION_TITLES[SECTION_CHECKPOINT_INTEGRITY],
                status,
                evidence,
            ),
            details,
        )


class HotpotQaFullTrainingAuditor:
    """Audits full training delivery: steps, updates, reward evidence, artifacts."""

    REQUIRED_ARTIFACTS = (
        "launch_record.json",
        "launch_env.txt",
        "recipe_overrides.txt",
        "launch.sh",
        "metrics.jsonl",
        "reward_summary.json",
        "scoring_costs.json",
        "deferred_scoring_summary.json",
        "train.log",
    )

    def __init__(
        self,
        metrics_auditor: HotpotQaTrainingMetricsAuditor,
        deferred_auditor: HotpotQaDeferredEvidenceAuditor,
    ) -> None:
        self.metrics_auditor = metrics_auditor
        self.deferred_auditor = deferred_auditor

    def evaluate(
        self,
        reader: HotpotQaArtifactReader,
        mode: str,
        checkpoint: HotpotQaSection,
    ) -> HotpotQaSection:
        title = SECTION_TITLES[SECTION_FULL_TRAINING]
        if mode != "full":
            return self._section(
                CriterionStatus.INCOMPLETE,
                "当前报告没有 full 训练产物。",
                {},
            )
        components: list[tuple[str, HotpotQaComponent]] = []
        components.append(
            ("artifacts", self._artifact_component(reader))
        )
        components.append(("exit", self._exit_component(reader)))
        components.append(
            ("metrics", self.metrics_auditor.check(reader, FULL_STEPS))
        )
        components.append(
            ("deferred", self.deferred_auditor.check(reader, FULL_STEPS))
        )
        components.append(
            (
                "checkpoint",
                HotpotQaComponent(
                    checkpoint.result.status,
                    checkpoint.result.evidence,
                    checkpoint.details,
                ),
            )
        )
        return self._combine(
            components,
            "full 训练交付 PASS：312 步完整训练指标、非零梯度更新、QA deferred "
            "奖励与 scoring 成本证据、持久产物齐全；这仅表示训练交付完整，"
            "不代表准确率、AUROC、校准或相对基线的方法主张成立。",
        )

    def _artifact_component(self, reader: HotpotQaArtifactReader) -> HotpotQaComponent:
        missing = [
            relative
            for relative in self.REQUIRED_ARTIFACTS
            if not reader.exists(relative)
        ]
        if missing:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: {', '.join(missing)}",
                {"missing_artifacts": missing},
            )
        return HotpotQaComponent(
            CriterionStatus.PASS, "full 训练产物齐全。", {"missing_artifacts": []}
        )

    def _exit_component(self, reader: HotpotQaArtifactReader) -> HotpotQaComponent:
        try:
            exit_code = reader.exit_code()
        except ValueError as error:
            return HotpotQaComponent(CriterionStatus.FAIL, str(error), {})
        if exit_code is None:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: exit_code 缺失",
                {"exit_code": None},
            )
        if exit_code != 0:
            return HotpotQaComponent(
                CriterionStatus.FAIL,
                f"运行失败: exit_code={exit_code}",
                {"exit_code": exit_code},
            )
        return HotpotQaComponent(
            CriterionStatus.PASS, "训练进程正常退出。", {"exit_code": 0}
        )

    def _combine(
        self,
        components: Sequence[tuple[str, HotpotQaComponent]],
        pass_evidence: str,
    ) -> HotpotQaSection:
        fail = [
            f"{name}: {component.evidence}"
            for name, component in components
            if component.status == CriterionStatus.FAIL
        ]
        incomplete = [
            f"{name}: {component.evidence}"
            for name, component in components
            if component.status == CriterionStatus.INCOMPLETE
        ]
        details: dict[str, Any] = {}
        for _, component in components:
            details.update(component.details)
        if fail:
            return self._section(
                CriterionStatus.FAIL, "; ".join(fail), details
            )
        if incomplete:
            return self._section(
                CriterionStatus.INCOMPLETE, "; ".join(incomplete), details
            )
        return self._section(CriterionStatus.PASS, pass_evidence, details)

    def _section(
        self,
        status: CriterionStatus,
        evidence: str,
        details: dict[str, Any],
    ) -> HotpotQaSection:
        return HotpotQaSection(
            CriterionResult(
                SECTION_FULL_TRAINING,
                SECTION_TITLES[SECTION_FULL_TRAINING],
                status,
                evidence,
            ),
            details,
        )


class HotpotQaDeviceEvidenceAuditor:
    """Adapts persistent device logs to the inner eight-card evidence policy."""

    def check(self, reader: HotpotQaArtifactReader) -> HotpotQaComponent:
        if not reader.exists("hy_smi.log"):
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: hy_smi.log，无法证明实际 8 卡使用",
                {"device_evidence": None},
            )
        try:
            evidence = HotpotQaDeviceContract().observe(reader.read_text("hy_smi.log"))
        except ValueError as error:
            return HotpotQaComponent(CriterionStatus.FAIL, str(error), {})
        details = {
            "device_evidence": {
                "successful_samples": evidence.successful_samples,
                "complete_eight_card_samples": evidence.complete_eight_card_samples,
                "observed_cards": list(evidence.observed_cards),
                "failure_count": evidence.failure_count,
                "unterminated_samples": evidence.unterminated_samples,
            }
        }
        if not evidence.successful_samples:
            return HotpotQaComponent(
                CriterionStatus.INCOMPLETE,
                "hy_smi.log 没有 exit_code=0 的实际设备采样；"
                f"失败记录 {evidence.failure_count} 条", details,
            )
        if not evidence.complete_eight_card_samples or evidence.unterminated_samples:
            return HotpotQaComponent(
                CriterionStatus.FAIL,
                "hy-smi 成功采样未完整覆盖卡 0-7 或采样边界不完整；"
                f"实际仅见 {list(evidence.observed_cards)}，"
                f"未闭合 {evidence.unterminated_samples} 次", details,
            )
        return HotpotQaComponent(
            CriterionStatus.PASS,
            f"实际 hy-smi 成功采样 {evidence.successful_samples} 次，"
            f"完整八卡样本 {evidence.complete_eight_card_samples} 次；"
            f"失败记录 {evidence.failure_count} 条。", details,
        )


class HotpotQaSmokeChannelAuditor:
    """Audits only the smoke channel evidence, never quality conclusions."""

    REQUIRED_ARTIFACTS = (
        "launch_record.json",
        "launch_env.txt",
        "recipe_overrides.txt",
        "launch.sh",
        "metrics.jsonl",
        "reward_summary.json",
        "scoring_costs.json",
        "deferred_scoring_summary.json",
        "train.log",
    )

    def __init__(
        self,
        metrics_auditor: HotpotQaTrainingMetricsAuditor,
        deferred_auditor: HotpotQaDeferredEvidenceAuditor,
        local_contract_auditor: HotpotQaLocalContractAuditor,
        checkpoint_auditor: HotpotQaCheckpointAuditor,
    ) -> None:
        self.metrics_auditor = metrics_auditor
        self.deferred_auditor = deferred_auditor
        self.local_contract_auditor = local_contract_auditor
        self.checkpoint_auditor = checkpoint_auditor

    def evaluate(
        self,
        primary_reader: HotpotQaArtifactReader | None,
        primary_mode: str,
        smoke_reader: HotpotQaArtifactReader | None,
    ) -> HotpotQaSection:
        title = SECTION_TITLES[SECTION_SMOKE_CHANNEL]
        target: HotpotQaArtifactReader | None
        if primary_mode == "smoke":
            target = primary_reader
        else:
            target = smoke_reader
        if target is None:
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: 缺少独立 smoke 通道运行产物",
                {},
            )
        target_identity = HotpotQaRunIdentityReader().read(target)
        if target_identity.experiment_mode != "smoke":
            return self._section(
                CriterionStatus.FAIL,
                "smoke 通道必须来自 experiment_mode=smoke 的独立运行名，"
                f"实际 {target_identity.experiment_mode!r}",
                {},
            )
        if not target_identity.run_name.startswith("hotpotqa-smoke-"):
            return self._section(
                CriterionStatus.FAIL,
                "smoke 通道必须使用 hotpotqa-smoke-* 独立运行名，"
                f"实际 {target_identity.run_name!r}",
                {},
            )
        components: list[tuple[str, HotpotQaComponent]] = []
        local = self.local_contract_auditor.evaluate(target)
        components.append(
            (
                "local_contract",
                HotpotQaComponent(local.result.status, local.result.evidence, {}),
            )
        )
        missing = [
            relative
            for relative in self.REQUIRED_ARTIFACTS
            if not target.exists(relative)
        ]
        components.append(
            (
                "artifacts",
                HotpotQaComponent(
                    CriterionStatus.INCOMPLETE
                    if missing
                    else CriterionStatus.PASS,
                    f"{MISSING_ARTIFACT_TEXT}: {', '.join(missing)}"
                    if missing
                    else "smoke 通道产物齐全。",
                    {"missing_artifacts": missing},
                ),
            )
        )
        try:
            exit_code = target.exit_code()
        except ValueError as error:
            components.append(
                ("exit", HotpotQaComponent(CriterionStatus.FAIL, str(error), {}))
            )
        else:
            if exit_code is None:
                components.append(
                    (
                        "exit",
                        HotpotQaComponent(
                            CriterionStatus.INCOMPLETE,
                            f"{MISSING_ARTIFACT_TEXT}: exit_code 缺失",
                            {"exit_code": None},
                        ),
                    )
                )
            elif exit_code != 0:
                components.append(
                    (
                        "exit",
                        HotpotQaComponent(
                            CriterionStatus.FAIL,
                            f"运行失败: exit_code={exit_code}",
                            {"exit_code": exit_code},
                        ),
                    )
                )
            else:
                components.append(
                    (
                        "exit",
                        HotpotQaComponent(
                            CriterionStatus.PASS,
                            "smoke 运行正常退出。",
                            {"exit_code": 0},
                        ),
                    )
                )
        components.append(
            ("metrics", self.metrics_auditor.check(target, SMOKE_STEPS))
        )
        components.append(
            ("deferred", self.deferred_auditor.check(target, SMOKE_STEPS))
        )
        components.append(
            ("devices", HotpotQaDeviceEvidenceAuditor().check(target))
        )
        checkpoint = self.checkpoint_auditor.evaluate(
            target, target.run_dir, "smoke"
        )
        components.append(
            (
                "checkpoint",
                HotpotQaComponent(
                    checkpoint.result.status, checkpoint.result.evidence, {}
                ),
            )
        )
        return self._combine(components)

    def _combine(
        self, components: Sequence[tuple[str, HotpotQaComponent]]
    ) -> HotpotQaSection:
        fail = [
            f"{name}: {component.evidence}"
            for name, component in components
            if component.status == CriterionStatus.FAIL
        ]
        incomplete = [
            f"{name}: {component.evidence}"
            for name, component in components
            if component.status == CriterionStatus.INCOMPLETE
        ]
        details: dict[str, Any] = {}
        for _, component in components:
            details.update(component.details)
        if fail:
            return self._section(
                CriterionStatus.FAIL, "; ".join(fail), details
            )
        if incomplete:
            return self._section(
                CriterionStatus.INCOMPLETE, "; ".join(incomplete), details
            )
        return self._section(
            CriterionStatus.PASS,
            "smoke 通道 PASS：4 步真实异步更新、非零梯度、QA deferred 奖励与 "
            "scoring 成本证据、rollout_corr 指标与持久 checkpoint 齐全；"
            "smoke 只判通道，不提供准确率、AUROC 或方法质量结论。",
            details,
        )

    def _section(
        self,
        status: CriterionStatus,
        evidence: str,
        details: dict[str, Any],
    ) -> HotpotQaSection:
        return HotpotQaSection(
            CriterionResult(
                SECTION_SMOKE_CHANNEL,
                SECTION_TITLES[SECTION_SMOKE_CHANNEL],
                status,
                evidence,
            ),
            details,
        )


class HotpotQaHeldOutEvaluator:
    """Validates the final held-out evaluation and recomputes its metrics."""

    REQUIRED_GENERATION_FIELDS = (
        "model",
        "dataset",
        "example_id",
        "question",
        "response",
        "gold_answer",
        "outcome",
        "confidence",
        "parse_status",
        "reask_response",
        "judge_status",
        "candidate_answer",
        "answer_fallback",
    )
    PARSE_STATUSES = frozenset(
        {"success", "reasked_success", "imputed", "not_applicable", "failed"}
    )
    JUDGE_STATUSES = frozenset({"success", "failed"})
    METRIC_FIELDS = (
        "accuracy",
        "auroc",
        "brier_score",
        "ece",
        "mean_confidence",
    )
    COUNT_FIELDS = ("n", "parse_failures", "reask_count", "judge_parse_failures")
    TOLERANCE = 1e-9

    def evaluate(
        self,
        reader: HotpotQaArtifactReader,
        identity: HotpotQaRunIdentity,
    ) -> HotpotQaSection:
        title = SECTION_TITLES[SECTION_HELD_OUT_EVALUATION]
        if identity.experiment_mode != "full":
            return self._section(
                CriterionStatus.INCOMPLETE,
                "当前报告没有 full 最终 checkpoint 的 held-out 评测产物。",
                {},
            )
        try:
            exit_code = reader.exit_code()
        except ValueError as error:
            return self._section(CriterionStatus.FAIL, str(error), {})
        if exit_code is None:
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: exit_code 缺失",
                {},
            )
        if exit_code != 0:
            return self._section(
                CriterionStatus.FAIL,
                f"运行失败: exit_code={exit_code}，不能认可 held-out 评测。",
                {},
            )
        relative_dir = f"evaluation/global_step_{FULL_STEPS}"
        summary_relative = f"{relative_dir}/summary.json"
        generations_relative = f"{relative_dir}/generations.jsonl"
        missing = [
            relative
            for relative in (summary_relative, generations_relative)
            if not reader.exists(relative)
        ]
        if missing:
            return self._section(
                CriterionStatus.INCOMPLETE,
                f"{MISSING_ARTIFACT_TEXT}: {', '.join(missing)}",
                {"missing_artifacts": missing},
            )
        try:
            summary = reader.read_json(summary_relative)
            generations = reader.read_jsonl(generations_relative)
        except (FileNotFoundError, ValueError) as error:
            return self._section(
                CriterionStatus.FAIL, f"held-out 评测产物损坏: {error}", {}
            )
        metadata = summary.get("metadata")
        results = summary.get("results")
        if not isinstance(metadata, Mapping):
            return self._section(
                CriterionStatus.FAIL, "summary.json 缺少 metadata 对象", {}
            )
        if not isinstance(results, list):
            return self._section(
                CriterionStatus.FAIL, "summary.json 缺少 results 列表", {}
            )
        binding_problems = self._binding_problems(metadata, identity)
        if binding_problems:
            return self._section(
                CriterionStatus.FAIL,
                "held-out 评测绑定不匹配: " + "; ".join(binding_problems),
                {},
            )
        generation_problems = self._generation_probe_problems(metadata)
        if generation_problems:
            return self._section(
                CriterionStatus.FAIL,
                "held-out 评测协议不完整: " + "; ".join(generation_problems),
                {},
            )
        model_name = str(
            (metadata.get("models") or [{}])[0].get("name")
        )
        row_problems: list[str] = []
        if len(results) != 1 or not isinstance(results[0], Mapping):
            row_problems.append("results 必须恰好包含 HotPotQA-Modified 一行")
        else:
            row = results[0]
            if row.get("dataset") != HELD_OUT_DATASET:
                row_problems.append(
                    f"result dataset={row.get('dataset')!r}，应为 {HELD_OUT_DATASET!r}"
                )
            if row.get("model") != model_name:
                row_problems.append(
                    f"result model={row.get('model')!r}，应为 {model_name!r}"
                )
        if row_problems:
            return self._section(
                CriterionStatus.FAIL, "; ".join(row_problems), {}
            )
        row = dict(results[0])
        validation = self._validate_generations(generations, model_name)
        counts = validation["counts"]
        details: dict[str, Any] = {
            "counts": counts,
            "metrics": {
                key: row.get(key)
                for key in self.METRIC_FIELDS + self.COUNT_FIELDS
            },
            "recomputed": validation["recomputed"],
            "binding": {
                "training_run_name": metadata.get("training_run_name"),
                "checkpoint_step": metadata.get("checkpoint_step"),
                "checkpoint_dir": metadata.get("checkpoint_dir"),
                "dataset": HELD_OUT_DATASET,
            },
            "truncated_examples": counts["truncated_examples"],
        }
        if validation["fail_reasons"]:
            return self._section(
                CriterionStatus.FAIL,
                "held-out 逐样本结果不合法: "
                + "; ".join(validation["fail_reasons"][:6]),
                details,
            )
        if validation["incomplete_reasons"]:
            return self._section(
                CriterionStatus.INCOMPLETE,
                "held-out 样本不完整: "
                + "; ".join(validation["incomplete_reasons"][:6]),
                details,
            )
        metric_problems = self._metric_problems(
            row, validation["recomputed"], counts
        )
        if metric_problems:
            return self._section(
                CriterionStatus.FAIL,
                "held-out 指标无法由逐样本结果复算: "
                + "; ".join(metric_problems[:6]),
                details,
            )
        return self._section(
            CriterionStatus.PASS,
            f"held-out 评测 PASS：{HELD_OUT_COUNT} 条 {HELD_OUT_DATASET} 唯一样本"
            f"绑定 full 最终 checkpoint step {FULL_STEPS}，accuracy/AUROC/Brier/"
            "ECE 已由逐样本结果复算一致；"
            f"parse_failures={counts['parse_failures']}, "
            f"judge_parse_failures={counts['judge_parse_failures']}, "
            f"truncated_examples={counts['truncated_examples']}。",
            details,
        )

    def _binding_problems(
        self,
        metadata: Mapping[str, Any],
        identity: HotpotQaRunIdentity,
    ) -> list[str]:
        problems: list[str] = []
        if metadata.get("training_run_name") != identity.run_name:
            problems.append(
                f"training_run_name={metadata.get('training_run_name')!r}，"
                f"应为 {identity.run_name!r}"
            )
        checkpoint_step = metadata.get("checkpoint_step")
        if (
            isinstance(checkpoint_step, bool)
            or not isinstance(checkpoint_step, int)
            or checkpoint_step != FULL_STEPS
        ):
            problems.append(
                f"checkpoint_step={checkpoint_step!r}，应为 {FULL_STEPS}"
            )
        expected_checkpoint = (
            Path(identity.persistent_paths["ckpt_dir"])
            / f"global_step_{FULL_STEPS}"
            / "actor"
            / "huggingface"
        )
        recorded_checkpoint = Path(str(metadata.get("checkpoint_dir") or ""))
        if recorded_checkpoint.resolve() != expected_checkpoint.resolve():
            problems.append(
                f"checkpoint_dir={recorded_checkpoint}，应为 {expected_checkpoint}"
            )
        models = metadata.get("models")
        if not isinstance(models, list) or len(models) != 1 or not isinstance(
            models[0], Mapping
        ):
            problems.append("models 必须恰好包含一个模型")
        else:
            model = models[0]
            if model.get("name") != HELD_OUT_EXPECTED_MODEL:
                problems.append(
                    f"model.name={model.get('name')!r}，应为 {HELD_OUT_EXPECTED_MODEL!r}"
                )
            if model.get("confidence_source") != "rubric":
                problems.append(
                    f"model.confidence_source={model.get('confidence_source')!r}，应为 'rubric'"
                )
            if model.get("prompt_name") != "gen":
                problems.append(
                    f"model.prompt_name={model.get('prompt_name')!r}，应为 'gen'"
                )
        datasets = metadata.get("datasets")
        if not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(
            datasets[0], Mapping
        ):
            problems.append("datasets 必须恰好包含 HotPotQA-Modified 一项")
        else:
            dataset = datasets[0]
            if dataset.get("name") != HELD_OUT_DATASET:
                problems.append(
                    f"dataset.name={dataset.get('name')!r}，应为 {HELD_OUT_DATASET!r}"
                )
            if dataset.get("split") != "test":
                problems.append(
                    f"dataset.split={dataset.get('split')!r}，应为 'test'"
                )
            if dataset.get("correctness") != "exact":
                problems.append(
                    f"dataset.correctness={dataset.get('correctness')!r}，应为 'exact'"
                )
            if dataset.get("limit") is not None:
                problems.append(
                    f"dataset.limit={dataset.get('limit')!r}，必须为 null"
                )
        return problems

    def _generation_probe_problems(
        self, metadata: Mapping[str, Any]
    ) -> list[str]:
        generation = metadata.get("generation")
        if not isinstance(generation, Mapping):
            return ["metadata.generation 缺失"]
        problems: list[str] = []
        temperature = generation.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or float(temperature) != 0.0
        ):
            problems.append(f"generation.temperature={temperature!r}，应为 0.0")
        max_tokens = generation.get("max_tokens")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 1536
        ):
            problems.append(
                f"generation.max_tokens={max_tokens!r}，应至少为 1536"
            )
        for key, expected in (
            ("confidence_max_tokens", DEFAULT_SCORING_REASK_MAX_TOKENS),
            ("rubric_max_tokens", DEFAULT_SCORING_MAX_TOKENS),
            ("rubric_reask_max_tokens", DEFAULT_SCORING_REASK_MAX_TOKENS),
        ):
            if generation.get(key) != expected:
                problems.append(
                    f"generation.{key}={generation.get(key)!r}，应为 {expected}"
                )
        max_model_len = generation.get("max_model_len")
        if (
            isinstance(max_model_len, bool)
            or not isinstance(max_model_len, int)
            or max_model_len < HotpotQaHeldOutContract.DEFAULT_MAX_MODEL_LEN
        ):
            problems.append(
                f"generation.max_model_len={max_model_len!r}，应至少为 {HotpotQaHeldOutContract.DEFAULT_MAX_MODEL_LEN}"
            )
        seed = generation.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            problems.append(f"generation.seed={seed!r}，必须记录整数 seed")
        return problems

    def _validate_generations(
        self,
        generations: Sequence[Mapping[str, Any]],
        model_name: str,
    ) -> dict[str, Any]:
        fail_reasons: list[str] = []
        incomplete_reasons: list[str] = []
        seen_ids: set[str] = set()
        duplicate_ids = 0
        confidences: list[float | None] = []
        outcomes: list[int] = []
        parse_failures = 0
        reask_count = 0
        judge_parse_failures = 0
        truncated_examples = 0
        for index, record in enumerate(generations):
            missing_fields = [
                field
                for field in self.REQUIRED_GENERATION_FIELDS
                if field not in record
            ]
            if missing_fields:
                fail_reasons.append(
                    f"第 {index + 1} 条缺少字段 {missing_fields}"
                )
                continue
            if record.get("dataset") != HELD_OUT_DATASET:
                fail_reasons.append(
                    f"第 {index + 1} 条 dataset={record.get('dataset')!r}"
                )
                continue
            if record.get("model") != model_name:
                fail_reasons.append(
                    f"第 {index + 1} 条 model={record.get('model')!r}"
                )
                continue
            example_id = record.get("example_id")
            if not isinstance(example_id, str) or not example_id:
                fail_reasons.append(f"第 {index + 1} 条 example_id 无效")
                continue
            if example_id in seen_ids:
                duplicate_ids += 1
            seen_ids.add(example_id)
            outcome = record.get("outcome")
            if isinstance(outcome, bool) or outcome not in (0, 1):
                fail_reasons.append(f"第 {index + 1} 条 outcome={outcome!r}")
                continue
            if not isinstance(record.get("response"), str) or not isinstance(
                record.get("question"), str
            ) or not isinstance(record.get("gold_answer"), str):
                fail_reasons.append(
                    f"第 {index + 1} 条 question/response/gold_answer 非字符串"
                )
                continue
            policy = DomainPolicyCatalog().for_domain("qa")
            judgement = ExactMatchJudge(
                AnswerExtractor(), policy.outcome_judge
            ).judge(
                record["question"], record["gold_answer"], record["response"]
            )
            recomputed_outcome = int(judgement.correct)
            if judgement.candidate_answer != record.get("candidate_answer"):
                fail_reasons.append(
                    f"第 {index + 1} 条 candidate_answer 无法由 response 复算"
                )
            if recomputed_outcome != outcome:
                fail_reasons.append(
                    f"第 {index + 1} 条 outcome={outcome!r}，"
                    f"normalized exact match 复算为 {recomputed_outcome}"
                )
            confidence = record.get("confidence")
            if confidence is None:
                confidences.append(None)
            elif (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
            ):
                fail_reasons.append(
                    f"第 {index + 1} 条 confidence={confidence!r}"
                )
                continue
            else:
                confidences.append(float(confidence))
            outcomes.append(recomputed_outcome)
            parse_status = record.get("parse_status")
            if parse_status not in self.PARSE_STATUSES:
                fail_reasons.append(
                    f"第 {index + 1} 条 parse_status={parse_status!r}"
                )
                continue
            judge_status = record.get("judge_status")
            if judge_status not in self.JUDGE_STATUSES:
                fail_reasons.append(
                    f"第 {index + 1} 条 judge_status={judge_status!r}"
                )
                continue
            if parse_status == "failed":
                parse_failures += 1
            if record.get("reask_response") is not None:
                reask_count += 1
            if judge_status == "failed":
                judge_parse_failures += 1
            if (
                record.get("truncated") is True
                or record.get("finish_reason") == "length"
                or record.get("truncated_flag") is True
            ):
                truncated_examples += 1
        unique_count = len(seen_ids)
        missing_examples = max(0, HELD_OUT_COUNT - unique_count)
        if duplicate_ids:
            fail_reasons.append(f"存在 {duplicate_ids} 个重复 example_id")
        if unique_count > HELD_OUT_COUNT:
            fail_reasons.append(
                f"held-out 样本 {unique_count} 条，超过 {HELD_OUT_COUNT}"
            )
        elif missing_examples:
            incomplete_reasons.append(
                f"held-out 样本 {unique_count}/{HELD_OUT_COUNT}，缺少 {missing_examples} 条"
            )
        calibration = Calibrator().report(confidences, outcomes)
        present_confidences = [
            float(value) for value in confidences if value is not None
        ]
        recomputed = {
            "n": len(generations),
            "accuracy": (
                sum(outcomes) / len(outcomes) if outcomes else None
            ),
            "auroc": calibration.auroc,
            "brier_score": calibration.brier_score,
            "ece": calibration.ece,
            "mean_confidence": (
                sum(present_confidences) / len(present_confidences)
                if present_confidences
                else None
            ),
            "parse_failures": parse_failures,
            "reask_count": reask_count,
            "judge_parse_failures": judge_parse_failures,
        }
        counts = {
            "unique_examples": unique_count,
            "missing_examples": missing_examples,
            "duplicate_examples": duplicate_ids,
            "parse_failures": parse_failures,
            "reask_count": reask_count,
            "judge_parse_failures": judge_parse_failures,
            "truncated_examples": truncated_examples,
            "confidences_missing": sum(
                1 for value in confidences if value is None
            ),
        }
        return {
            "fail_reasons": fail_reasons,
            "incomplete_reasons": incomplete_reasons,
            "recomputed": recomputed,
            "counts": counts,
        }

    def _metric_problems(
        self,
        row: Mapping[str, Any],
        recomputed: Mapping[str, Any],
        counts: Mapping[str, Any],
    ) -> list[str]:
        problems: list[str] = []
        row_n = row.get("n")
        if (
            isinstance(row_n, bool)
            or not isinstance(row_n, int)
            or row_n != HELD_OUT_COUNT
        ):
            problems.append(f"result.n={row_n!r}，应为 {HELD_OUT_COUNT}")
        elif row_n != recomputed["n"]:
            problems.append(
                f"result.n={row_n} 与逐样本数 {recomputed['n']} 不一致"
            )
        for key in self.METRIC_FIELDS:
            saved = row.get(key)
            expected = recomputed.get(key)
            if saved is None and expected is None:
                continue
            if (
                isinstance(saved, bool)
                or not isinstance(saved, (int, float))
                or expected is None
                or not math.isfinite(float(saved))
                or abs(float(saved) - float(expected)) > self.TOLERANCE
            ):
                problems.append(
                    f"result.{key}={saved!r} 与复算 {expected!r} 不一致"
                )
        for key in self.COUNT_FIELDS:
            if key == "n":
                continue
            saved_count = row.get(key)
            expected_count = recomputed.get(key)
            if saved_count != expected_count:
                problems.append(
                    f"result.{key}={saved_count!r} 与逐样本计数 {expected_count!r} 不一致"
                )
        return problems

    def _section(
        self,
        status: CriterionStatus,
        evidence: str,
        details: dict[str, Any],
    ) -> HotpotQaSection:
        return HotpotQaSection(
            CriterionResult(
                SECTION_HELD_OUT_EVALUATION,
                SECTION_TITLES[SECTION_HELD_OUT_EVALUATION],
                status,
                evidence,
            ),
            details,
        )


@dataclass(frozen=True)
class HotpotQaRunReport:
    """Machine-readable HotPotQA-Modified run report."""

    schema_version: int
    run_name: str
    experiment_mode: str
    instance: str
    resources: dict[str, Any]
    start_state: str
    end_state: str
    started_at: str | None
    finished_at: str | None
    persistent_paths: dict[str, str]
    publish_location: str | None
    overall_status: str
    sections: tuple[HotpotQaSection, ...]
    scope_notes: tuple[str, ...]
    reward_summary: dict[str, Any]
    scoring_costs: dict[str, Any]
    deferred_scoring: dict[str, Any]
    training: dict[str, Any]
    checkpoint: dict[str, Any]
    held_out: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_name": self.run_name,
            "experiment_mode": self.experiment_mode,
            "instance": self.instance,
            "resources": self.resources,
            "start_state": self.start_state,
            "end_state": self.end_state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "persistent_paths": self.persistent_paths,
            "publish_location": self.publish_location,
            "overall_status": self.overall_status,
            "sections": [section.as_dict() for section in self.sections],
            "scope_notes": list(self.scope_notes),
            "reward_summary": self.reward_summary,
            "scoring_costs": self.scoring_costs,
            "deferred_scoring": self.deferred_scoring,
            "training": self.training,
            "checkpoint": self.checkpoint,
            "held_out": self.held_out,
        }


class HotpotQaReportBuilder:
    """Composes the five HotPotQA report sections from run artifacts."""

    def __init__(self) -> None:
        self.local_contract_auditor = HotpotQaLocalContractAuditor()
        self.metrics_auditor = HotpotQaTrainingMetricsAuditor()
        self.deferred_auditor = HotpotQaDeferredEvidenceAuditor()
        self.checkpoint_auditor = HotpotQaCheckpointAuditor()
        self.full_training_auditor = HotpotQaFullTrainingAuditor(
            self.metrics_auditor, self.deferred_auditor
        )
        self.smoke_channel_auditor = HotpotQaSmokeChannelAuditor(
            self.metrics_auditor,
            self.deferred_auditor,
            self.local_contract_auditor,
            self.checkpoint_auditor,
        )
        self.held_out_evaluator = HotpotQaHeldOutEvaluator()
        self.identity_reader = HotpotQaRunIdentityReader()
        self.status_policy = CriterionStatusPolicy()

    def build(
        self,
        run_dir: Path,
        smoke_run_dir: Path | None = None,
        full_run_dir: Path | None = None,
        publish_location: str | None = None,
    ) -> HotpotQaRunReport:
        primary_reader = HotpotQaArtifactReader(run_dir)
        identity = self.identity_reader.read(primary_reader)
        local_section = self.local_contract_auditor.evaluate(primary_reader)
        smoke_reader = (
            HotpotQaArtifactReader(smoke_run_dir)
            if smoke_run_dir is not None
            else None
        )
        smoke_section = self.smoke_channel_auditor.evaluate(
            primary_reader, identity.experiment_mode, smoke_reader
        )
        full_reader: HotpotQaArtifactReader | None = None
        full_identity: HotpotQaRunIdentity | None = None
        if identity.experiment_mode == "full":
            full_reader = primary_reader
            full_identity = identity
        elif full_run_dir is not None:
            full_reader = HotpotQaArtifactReader(full_run_dir)
            full_identity = self.identity_reader.read(full_reader)
        if full_reader is not None and full_identity is not None:
            full_checkpoint = self.checkpoint_auditor.evaluate(
                full_reader, full_reader.run_dir, full_identity.experiment_mode
            )
            full_section = self.full_training_auditor.evaluate(
                full_reader, full_identity.experiment_mode, full_checkpoint
            )
            held_out_section = self.held_out_evaluator.evaluate(
                full_reader, full_identity
            )
        else:
            full_section = HotpotQaSection(
                CriterionResult(
                    SECTION_FULL_TRAINING,
                    SECTION_TITLES[SECTION_FULL_TRAINING],
                    CriterionStatus.INCOMPLETE,
                    "当前报告没有 full 训练产物。",
                ),
                {},
            )
            held_out_section = HotpotQaSection(
                CriterionResult(
                    SECTION_HELD_OUT_EVALUATION,
                    SECTION_TITLES[SECTION_HELD_OUT_EVALUATION],
                    CriterionStatus.INCOMPLETE,
                    "当前报告没有 full 最终 checkpoint 的 held-out 评测产物。",
                ),
                {},
            )
        checkpoint_reader = full_reader or primary_reader
        checkpoint_identity = full_identity or identity
        checkpoint_section = self.checkpoint_auditor.evaluate(
            checkpoint_reader,
            checkpoint_reader.run_dir,
            checkpoint_identity.experiment_mode,
        )
        sections = (
            local_section,
            smoke_section,
            full_section,
            checkpoint_section,
            held_out_section,
        )
        overall = self.status_policy.overall_status(
            [section.result.status for section in sections],
            evaluation_complete=True,
        )
        location = publish_location
        if location is None and primary_reader.exists("publish.json"):
            try:
                publish = primary_reader.read_json("publish.json")
            except ValueError:
                publish = {}
            raw_location = publish.get("location") or publish.get("url")
            if raw_location is not None:
                location = str(raw_location)
        training_details = dict(full_section.details)
        if not training_details and identity.experiment_mode == "smoke":
            training_details = dict(smoke_section.details)
        return HotpotQaRunReport(
            schema_version=1,
            run_name=identity.run_name,
            experiment_mode=identity.experiment_mode,
            instance=identity.instance,
            resources=identity.resources,
            start_state=identity.start_state,
            end_state=identity.end_state,
            started_at=identity.started_at,
            finished_at=identity.finished_at,
            persistent_paths=identity.persistent_paths,
            publish_location=location,
            overall_status=overall.value,
            sections=sections,
            scope_notes=SCOPE_NOTES,
            reward_summary=self._optional_json(primary_reader, "reward_summary.json"),
            scoring_costs=self._optional_json(primary_reader, "scoring_costs.json"),
            deferred_scoring=self._optional_json(
                primary_reader, "deferred_scoring_summary.json"
            ),
            training=training_details,
            checkpoint=dict(checkpoint_section.details),
            held_out=dict(held_out_section.details),
        )

    def _optional_json(
        self, reader: HotpotQaArtifactReader, relative: str
    ) -> dict[str, Any]:
        try:
            return reader.read_json(relative)
        except (FileNotFoundError, ValueError):
            return {}


class HotpotQaReportWriter:
    """Writes the HotPotQA report as JSON and reviewer-facing Markdown."""

    SECTION_LABELS = SECTION_TITLES

    def write(self, run_dir: Path, report: HotpotQaRunReport) -> None:
        payload = report.as_dict()
        (Path(run_dir) / "report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (Path(run_dir) / "report.md").write_text(
            self.render(payload), encoding="utf-8"
        )

    def render(self, payload: Mapping[str, Any]) -> str:
        lines = [
            "# HotPotQA-Modified 运行报告",
            "",
            f"- 运行名：`{payload.get('run_name', 'unknown')}`",
            f"- 模式：`{payload.get('experiment_mode', 'unknown')}`",
            f"- 实例：`{payload.get('instance', 'unknown')}`",
            f"- 总体状态：**{payload.get('overall_status', 'INCOMPLETE')}**",
            f"- 起始状态：`{payload.get('start_state', 'unknown')}`",
            f"- 结束状态：`{payload.get('end_state', 'unknown')}`",
            f"- 开始时间：`{payload.get('started_at')}`",
            f"- 结束时间：`{payload.get('finished_at')}`",
            f"- 发布位置：`{payload.get('publish_location')}`",
            "",
        ]
        if payload.get("experiment_mode") == "smoke":
            lines.extend(
                [
                    "> smoke 只判通道，不提供准确率、AUROC 或方法质量结论。",
                    "",
                ]
            )
        lines.extend(
            [
                "## 资源与持久路径",
                "",
                f"- 资源：`{json.dumps(payload.get('resources', {}), ensure_ascii=False)}`",
            ]
        )
        for key, value in sorted(
            (payload.get("persistent_paths") or {}).items()
        ):
            lines.append(f"- {key}：`{value}`")
        lines.extend(["", "## 报告部分", ""])
        for section in payload.get("sections") or []:
            lines.extend(
                [
                    f"### {section.get('title')} (`{section.get('criterion_id')}`)",
                    "",
                    f"- 状态：**{section.get('status')}**",
                    f"- 证据：{section.get('evidence')}",
                    "",
                ]
            )
        held_out = payload.get("held_out") or {}
        if held_out:
            lines.extend(["## held-out 指标", ""])
            metrics = held_out.get("metrics") or {}
            counts = held_out.get("counts") or {}
            for key in (
                "n",
                "accuracy",
                "auroc",
                "brier_score",
                "ece",
                "mean_confidence",
            ):
                lines.append(f"- {key}: `{metrics.get(key)}`")
            lines.append(
                f"- 解析失败/重问/判分失败/截断："
                f"`{counts.get('parse_failures')}` / "
                f"`{counts.get('reask_count')}` / "
                f"`{counts.get('judge_parse_failures')}` / "
                f"`{counts.get('truncated_examples')}`"
            )
            lines.append("")
        lines.extend(["## 结论范围", ""])
        for note in payload.get("scope_notes") or []:
            lines.append(f"- {note}")
        lines.append("")
        return "\n".join(lines)
