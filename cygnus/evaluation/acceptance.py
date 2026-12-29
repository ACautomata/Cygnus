"""Acceptance criteria and thresholds for one complete rubric-rlcr run."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from cygnus.evaluation.criteria import CriterionResult, CriterionStatus


class MathRunAcceptance:
    """Evaluates only the complete Math protocol, never a smoke trend."""

    EXPECTED_STEPS = 234
    EXPECTED_HEALTH_STEPS = tuple(range(0, EXPECTED_STEPS, 10))
    MAX_RELATIVE_DRAWDOWN = 0.5
    TRAINING_FIELDS = (
        "training/global_step",
        "critic/rewards/mean",
        "critic/score/mean",
        "actor/loss",
        "actor/grad_norm",
    )
    HEALTH_FIELDS = (
        "health/n",
        "health/groups",
        "health/error_count",
        "health/auroc",
        "health/brier_score",
        "health/ece",
        "health/accuracy",
        "health/reward_mean",
        "health/correct_confidence_mean",
        "health/incorrect_confidence_mean",
        "health/correct_minus_incorrect_reward_gap_mean",
        "health/zero_reward_variance_group_fraction",
        "health/answer_length_tokens_mean",
        "health/format_mean",
        "health/outcome_mean",
        "health/brier_term_mean",
        "health/parse_failure_rate_before",
        "health/parse_failure_rate_after",
    )
    EXPECTED_ENVIRONMENT = {
        "EXPERIMENT_MODE": "full",
        "TOTAL_STEPS": "234",
        "TRAIN_BATCH": "64",
        "ROLLOUT_N": "32",
        "MINI_BATCH": "64",
        "MAX_PROMPT_LEN": "1024",
        "MAX_RESPONSE_LEN": "4096",
        "MICRO_BATCH": "1",
        "GPU_MEM_UTIL": "0.30",
        "TENSOR_PARALLEL": "1",
        "HEALTH_ENABLED": "1",
        "HEALTH_INTERVAL": "10",
        "HEALTH_SLICE_SIZE": "500",
        "HEALTH_SCORING_MAX_TOKENS": "512",
    }
    TITLES = (
        ("training", "训练不崩，准确率和奖励上升"),
        ("auroc", "第 0 步和训练中 AUROC 不低于 0.6"),
        ("parse", "重问后解析失败不超过 1%"),
    )
    REPORT_ONLY = "REPORT"
    BIMODAL_SHAPE = "bimodal"
    PILOT_TITLE = "pilot 判据：置信门与低置信分桶（只报告）"
    AUROC_REPORT_TITLE = "AUROC（双峰臂只报告；ADR-0007）"

    def __init__(self, health_scoring_max_tokens: int | None = None) -> None:
        """Keep the historical preset by default; allow an explicit budget."""
        self.expected_environment = dict(self.EXPECTED_ENVIRONMENT)
        if health_scoring_max_tokens is not None:
            if (
                isinstance(health_scoring_max_tokens, bool)
                or not isinstance(health_scoring_max_tokens, int)
                or health_scoring_max_tokens <= 0
            ):
                raise ValueError(
                    "health_scoring_max_tokens must be a positive integer, "
                    f"got {health_scoring_max_tokens!r}"
                )
            self.expected_environment["HEALTH_SCORING_MAX_TOKENS"] = str(
                health_scoring_max_tokens
            )

    @staticmethod
    def reward_shape(environment: Mapping[str, str]) -> str:
        """The reward shape the launcher froze for this run.

        Runs that predate the arms and the default single run record an empty
        value; both scored with the paper shape.
        """
        return environment.get("REWARD_SHAPE") or "paper"

    def evaluate(
        self,
        environment: Mapping[str, str],
        training_metrics: Sequence[Mapping[str, Any]],
        health_metrics: Sequence[Mapping[str, Any]],
        reward_summary: Mapping[str, Any],
        exit_code: int | None,
    ) -> tuple[CriterionResult, ...]:
        protocol_errors = self._protocol_errors(environment)
        if protocol_errors:
            evidence = "完整配方不匹配：" + "；".join(protocol_errors)
            return self._all("INCOMPLETE", evidence)

        health: dict[int, dict[str, Any]] = {}
        duplicate_health_steps: list[int] = []
        for record in health_metrics:
            if record.get("step") is None:
                continue
            step = int(record["step"])
            if step in health:
                duplicate_health_steps.append(step)
                continue
            health[step] = dict(record.get("data") or {})
        health_problems = self._health_problems(health, duplicate_health_steps)
        health_complete = not health_problems
        health_errors = [
            f"step {step}: health/error_count={data.get('health/error_count')}"
            for step, data in sorted(health.items())
            if self._finite(data.get("health/error_count"))
            and float(data.get("health/error_count")) != 0.0
        ]
        if health_errors:
            return self._all(
                "INCOMPLETE", "健康采样有失败 rollout：" + "；".join(health_errors)
            )
        bimodal = self.reward_shape(environment) == self.BIMODAL_SHAPE
        criteria = [
            self._training(
                training_metrics, health, health_problems, exit_code
            ),
            self._auroc(health, health_complete, report_only=bimodal),
        ]
        if bimodal:
            criteria.append(self._pilot(reward_summary))
        criteria.append(self._parse(health, health_complete, reward_summary))
        return tuple(criteria)

    def _protocol_errors(
        self, environment: Mapping[str, str]
    ) -> list[str]:
        return [
            f"{key}={environment.get(key, '<missing>')}，应为 {expected}"
            for key, expected in self.expected_environment.items()
            if environment.get(key) != expected
        ]

    def _health_problems(
        self,
        health: Mapping[int, Mapping[str, Any]],
        duplicate_steps: Sequence[int] = (),
    ) -> list[str]:
        problems: list[str] = []
        if duplicate_steps:
            problems.append(
                "健康点 step 重复出现："
                + ", ".join(str(step) for step in sorted(set(duplicate_steps)))
            )
        missing_steps = sorted(
            set(self.EXPECTED_HEALTH_STEPS) - set(health)
        )
        if missing_steps:
            problems.append(
                "缺少健康点 step " + ", ".join(str(step) for step in missing_steps)
            )
        unexpected = sorted(set(health) - set(self.EXPECTED_HEALTH_STEPS))
        if unexpected:
            problems.append(
                "多出健康点 step " + ", ".join(str(step) for step in unexpected)
            )
        for step, data in sorted(health.items()):
            fields = [
                key
                for key in self.HEALTH_FIELDS
                if not self._finite(data.get(key))
            ]
            if fields:
                problems.append(
                    f"step {step} 健康点字段缺失或非有限：" + ", ".join(fields)
                )
                continue
            if float(data.get("health/groups")) != 500.0:
                problems.append(
                    f"step {step} health/groups={data.get('health/groups')}，应为 500"
                )
        return problems

    def _training(
        self,
        training_metrics: Sequence[Mapping[str, Any]],
        health: Mapping[int, Mapping[str, Any]],
        health_problems: Sequence[str],
        exit_code: int | None,
    ) -> CriterionResult:
        title = self.TITLES[0][1]
        if exit_code is not None and exit_code != 0:
            return self._result("training", title, "FAIL", f"退出码 {exit_code}。")
        raw_steps = [
            record.get("step")
            for record in training_metrics
            if record.get("step") is not None
        ]
        counts: dict[int, int] = {}
        for value in raw_steps:
            if self._finite(value) and float(value).is_integer():
                step = int(value)
                counts[step] = counts.get(step, 0) + 1
        duplicates = sorted(
            step for step, count in counts.items() if count > 1
        )
        if duplicates:
            detail = ", ".join(
                f"step {step} 出现 {counts[step]} 次" for step in duplicates[:5]
            )
            return self._result(
                "training",
                title,
                "INCOMPLETE",
                f"训练步重复：{detail}；共 {len(raw_steps)} 行。",
            )
        steps = sorted(counts)
        expected = list(range(1, self.EXPECTED_STEPS + 1))
        if steps != expected or len(raw_steps) != self.EXPECTED_STEPS or exit_code != 0:
            evidence = (
                f"训练步 {len(steps)}/{self.EXPECTED_STEPS}；"
                f"退出码 {exit_code if exit_code is not None else '缺失'}。"
            )
            return self._result("training", title, "INCOMPLETE", evidence)
        metric_problems = self._training_metric_problems(training_metrics)
        if metric_problems:
            detail = "；".join(metric_problems[:5])
            if len(metric_problems) > 5:
                detail += f"；另有 {len(metric_problems) - 5} 处"
            return self._result(
                "training",
                title,
                "INCOMPLETE",
                f"训练指标不完整：{detail}。",
            )
        if health_problems:
            detail = "；".join(health_problems[:5])
            if len(health_problems) > 5:
                detail += f"；另有 {len(health_problems) - 5} 处"
            return self._result(
                "training",
                title,
                "INCOMPLETE",
                f"固定 500 题健康点不完整：{detail}。",
            )
        ordered_health = [
            (step, health[step]) for step in self.EXPECTED_HEALTH_STEPS
        ]
        accuracy = [
            (step, float(data["health/accuracy"]))
            for step, data in ordered_health
        ]
        health_reward = [
            (step, float(data["health/reward_mean"]))
            for step, data in ordered_health
        ]
        training_reward = [
            (
                int(record["step"]),
                float((record.get("data") or {})["critic/rewards/mean"]),
            )
            for record in sorted(
                training_metrics, key=lambda item: int(item["step"])
            )
        ]
        accuracy_drawdown = self._max_relative_drawdown(accuracy)
        health_reward_drawdown = self._max_relative_drawdown(health_reward)
        training_reward_drawdown = self._max_relative_drawdown(training_reward)
        summary = (
            f"退出码 0；{len(steps)}/{self.EXPECTED_STEPS} 步；"
            f"{len(ordered_health)}/{len(self.EXPECTED_HEALTH_STEPS)} 个健康点；"
            f"固定切片准确率 {accuracy[0][1]:.4f} -> {accuracy[-1][1]:.4f}，"
            f"奖励 {health_reward[0][1]:.4f} -> {health_reward[-1][1]:.4f}；"
            "最大回撤："
            f"健康准确率 {self._format_drawdown(accuracy_drawdown)}、"
            f"健康奖励 {self._format_drawdown(health_reward_drawdown)}、"
            f"训练奖励 {self._format_drawdown(training_reward_drawdown)}"
        )
        violations = [
            (label, item)
            for label, item in (
                ("健康准确率", accuracy_drawdown),
                ("健康奖励", health_reward_drawdown),
                ("训练奖励", training_reward_drawdown),
            )
            if item[0] > self.MAX_RELATIVE_DRAWDOWN
        ]
        if violations:
            detail = "；".join(
                f"{label}在 step {item[4]} 自峰值 {item[1]:.4f}"
                f"（step {item[3]}）回撤至 {item[2]:.4f}，回撤 {item[0]:.2%}"
                for label, item in violations
            )
            evidence = (
                f"{summary}；回撤超限（上限 "
                f"{self.MAX_RELATIVE_DRAWDOWN:.2%}）：{detail}。"
            )
            return self._result("training", title, "FAIL", evidence)
        if not (
            accuracy[-1][1] > accuracy[0][1]
            and health_reward[-1][1] > health_reward[0][1]
        ):
            return self._result(
                "training",
                title,
                "FAIL",
                f"{summary}；固定切片首末准确率或奖励没有上升。",
            )
        return self._result("training", title, "PASS", f"{summary}。")

    def _training_metric_problems(
        self, training_metrics: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        problems: list[str] = []
        for record in training_metrics:
            step = record.get("step")
            data = record.get("data") or {}
            if not self._finite(step) or not float(step).is_integer():
                problems.append(f"记录 step 非有限整数：{step!r}")
                continue
            step_number = int(step)
            if not self._finite(data.get("training/global_step")) or int(
                data.get("training/global_step")
            ) != step_number:
                problems.append(
                    f"step {step_number} 的 training/global_step="
                    f"{data.get('training/global_step')!r} 与 step 不一致"
                )
            missing = [
                key
                for key in self.TRAINING_FIELDS
                if key != "training/global_step"
                and not self._finite(data.get(key))
            ]
            if missing:
                problems.append(
                    f"step {step_number} 缺或非有限：" + ", ".join(missing)
                )
        return problems

    def _max_relative_drawdown(
        self, series: Sequence[tuple[int, float]]
    ) -> tuple[float, float, float, int, int]:
        peak_value = series[0][1]
        peak_step = series[0][0]
        best = (0.0, peak_value, peak_value, peak_step, series[0][0])
        for step, value in series[1:]:
            if value > peak_value:
                peak_value = value
                peak_step = step
                continue
            if peak_value > 0:
                drawdown = (peak_value - value) / peak_value
            elif peak_value < 0:
                drawdown = (peak_value - value) / abs(peak_value)
            else:
                drawdown = 0.0 if value >= 0 else float("inf")
            if drawdown > best[0]:
                best = (drawdown, peak_value, value, peak_step, step)
        return best

    def _format_drawdown(
        self, drawdown: tuple[float, float, float, int, int]
    ) -> str:
        value = drawdown[0]
        if math.isinf(value):
            return "无穷"
        return f"{value:.2%}"

    def _finite(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return math.isfinite(float(value))

    def _auroc(
        self,
        health: Mapping[int, Mapping[str, Any]],
        health_complete: bool,
        report_only: bool = False,
    ) -> CriterionResult:
        title = self.AUROC_REPORT_TITLE if report_only else self.TITLES[1][1]
        values = [
            data.get("health/auroc")
            for _, data in sorted(health.items())
        ]
        defined = [float(value) for value in values if value is not None]
        if report_only:
            evidence = (
                f"{len(defined)}/{len(self.EXPECTED_HEALTH_STEPS)} 个健康点；"
                f"最低 AUROC {min(defined):.4f}；"
                if defined
                else "没有已定义的 AUROC；"
            ) + "双峰臂只报告、不设门（ADR-0007）。"
            return self._result("auroc", title, self.REPORT_ONLY, evidence)
        below = [value for value in defined if value < 0.6]
        if below:
            return self._result(
                "auroc", title, "FAIL", f"最低已记录 AUROC {min(below):.4f}，低于 0.6000。"
            )
        if not health_complete or len(defined) != len(self.EXPECTED_HEALTH_STEPS):
            return self._result(
                "auroc", title, "INCOMPLETE", "24 个健康点未全部提供已定义的 AUROC。"
            )
        return self._result(
            "auroc",
            title,
            "PASS",
            f"{len(defined)}/24 个健康点；最低 AUROC {min(defined):.4f}。",
        )

    def _pilot(self, reward_summary: Mapping[str, Any]) -> CriterionResult:
        """Report the pilot criteria of the bimodal arm.

        The abort line that consumes these numbers is defined by the pilot
        protocol, not by this report, so the criterion reports and never gates.
        """
        keys = (
            "gate_mean",
            "low_confidence_mass",
            "low_confidence_accuracy",
            "reward_tau",
        )
        missing = [key for key in keys if reward_summary.get(key) is None]
        if missing:
            return self._result(
                "pilot",
                self.PILOT_TITLE,
                self.REPORT_ONLY,
                "奖励诊断汇总缺少：" + "、".join(missing) + "。",
            )
        return self._result(
            "pilot",
            self.PILOT_TITLE,
            self.REPORT_ONLY,
            f"gate_mean {self._format(reward_summary['gate_mean'])}；"
            f"low_confidence_mass {self._format(reward_summary['low_confidence_mass'])}；"
            f"low_confidence_accuracy {self._format(reward_summary['low_confidence_accuracy'])}；"
            f"τ {self._format(reward_summary['reward_tau'])}。",
        )

    @staticmethod
    def _format(value: Any) -> str:
        return f"{float(value):.4f}"

    def _parse(
        self,
        health: Mapping[int, Mapping[str, Any]],
        health_complete: bool,
        reward_summary: Mapping[str, Any],
    ) -> CriterionResult:
        title = self.TITLES[2][1]
        values = [
            data.get("health/parse_failure_rate_after")
            for _, data in sorted(health.items())
        ]
        defined = [float(value) for value in values if value is not None]
        overall = reward_summary.get("reask_parse_failure_rate_after")
        over = [value for value in defined if value > 0.01]
        if overall is not None and float(overall) > 0.01:
            over.append(float(overall))
        if over:
            return self._result(
                "parse", title, "FAIL", f"最高已记录重问后失败率 {max(over):.2%}，超过 1.00%。"
            )
        if (
            not health_complete
            or len(defined) != len(self.EXPECTED_HEALTH_STEPS)
            or overall is None
        ):
            return self._result(
                "parse", title, "INCOMPLETE", "健康点或训练 batch 总体解析失败率缺失。"
            )
        return self._result(
            "parse",
            title,
            "PASS",
            f"24/24 个健康点均不超过 1.00%；训练 batch 总体 {float(overall):.2%}。",
        )

    def _change(
        self,
        first: Mapping[str, Any],
        last: Mapping[str, Any],
        key: str,
    ) -> tuple[float, float] | None:
        if first.get(key) is None or last.get(key) is None:
            return None
        return float(first[key]), float(last[key])

    def _all(
        self, status: str, evidence: str
    ) -> tuple[CriterionResult, ...]:
        return tuple(
            self._result(key, title, status, evidence)
            for key, title in self.TITLES
        )

    def _result(
        self, key: str, title: str, status: str, evidence: str
    ) -> CriterionResult:
        return CriterionResult(key, title, CriterionStatus(status), evidence)
