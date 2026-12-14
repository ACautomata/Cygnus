"""Generate an auditable report from one rubric-rlcr run directory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from cygnus.health.attempts import HealthAttemptSelection


@dataclass(frozen=True)
class CriterionResult:
    """One acceptance criterion and the evidence available for its verdict."""

    criterion_id: str
    title: str
    status: str
    evidence: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationResult:
    """The completeness assessment and rows of the eight-dataset evaluation."""

    complete: bool
    results: tuple[dict[str, Any], ...]
    errors: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "complete": self.complete,
            "results": list(self.results),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class RunReport:
    """The machine-readable report shared by the JSON and Markdown writers."""

    run_name: str
    experiment_mode: str
    environment: dict[str, str]
    overall_status: str
    criteria: tuple[CriterionResult, ...]
    evaluation: EvaluationResult
    health: tuple[dict[str, Any], ...]
    health_issues: tuple[dict[str, Any], ...] = ()
    # The reward diagnostics summary the acceptance evaluator read, so the
    # Markdown writer can show the pilot series without reading files again.
    reward_summary: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "run_name": self.run_name,
            "experiment_mode": self.experiment_mode,
            "environment": self.environment,
            "overall_status": self.overall_status,
            "criteria": [item.as_dict() for item in self.criteria],
            "evaluation": self.evaluation.as_dict(),
            "health": {
                "checks": list(self.health),
                "issues": list(self.health_issues),
            },
            # Only present when the run wrote a reward summary, so a paper run
            # without one keeps its previous report shape.
            **(
                {"reward_summary": dict(self.reward_summary)}
                if self.reward_summary
                else {}
            ),
        }


class RunArtifactReader:
    """Reads frozen run artifacts without importing the training stack."""

    def environment(self, run_dir: Path) -> dict[str, str]:
        path = Path(run_dir) / "launch_env.txt"
        values: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key] = value
        return values

    def training_metrics(self, run_dir: Path) -> list[dict[str, Any]]:
        return self._jsonl(Path(run_dir) / "metrics.jsonl")

    def health_metrics(self, run_dir: Path) -> list[dict[str, Any]]:
        return self._jsonl(Path(run_dir) / "health_metrics.jsonl")

    def reward_summary(self, run_dir: Path) -> dict[str, Any]:
        return self._json(Path(run_dir) / "reward_summary.json")

    def evaluation_summary(self, run_dir: Path) -> dict[str, Any]:
        return self._json(Path(run_dir) / "evaluation" / "summary.json")

    def exit_code(self, run_dir: Path) -> int | None:
        path = Path(run_dir) / "exit_code"
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8").strip()
        return int(text) if text else None

    def _jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # An in-flight append can leave a torn final line. Missing
                # evidence remains INCOMPLETE in the acceptance evaluator.
                continue
        return records

    def _json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}


class AcceptanceEvaluator:
    """Evaluates only the complete Math protocol, never a smoke trend."""

    EXPECTED_STEPS = 234
    EXPECTED_HEALTH_STEPS = tuple(range(0, EXPECTED_STEPS, 10))
    EXPECTED_ENVIRONMENT = {
        "EXPERIMENT_MODE": "full",
        "TOTAL_STEPS": "234",
        "TRAIN_BATCH": "64",
        "ROLLOUT_N": "32",
        "MINI_BATCH": "64",
        "MAX_PROMPT_LEN": "1024",
        "MAX_RESPONSE_LEN": "4096",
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
    # ADR-0007: the bimodal arm trains a decision rather than a probability, so
    # its calibration metrics are report quantities, never gates. A criterion
    # with this status is shown and never changes the overall verdict.
    REPORT_ONLY = "REPORT"
    BIMODAL_SHAPE = "bimodal"
    PILOT_TITLE = "pilot 判据：置信门与低置信分桶（只报告）"
    AUROC_REPORT_TITLE = "AUROC（双峰臂只报告；ADR-0007）"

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

        steps = sorted(
            {
                int(record["step"])
                for record in training_metrics
                if record.get("step") is not None
            }
        )
        health = self._health_by_step(health_metrics)
        health_complete = self._health_complete(health)
        bimodal = self.reward_shape(environment) == self.BIMODAL_SHAPE
        criteria = [
            self._training(steps, health, health_complete, exit_code),
            self._auroc(health, health_complete, report_only=bimodal),
        ]
        if bimodal:
            criteria.append(self._pilot(reward_summary))
        criteria.append(self._parse(health, health_complete, reward_summary))
        return tuple(criteria)

    @staticmethod
    def reward_shape(environment: Mapping[str, str]) -> str:
        """The reward shape the launcher froze for this run.

        Runs that predate the arms and the default single run record an empty
        value; both scored with the paper shape.
        """
        return environment.get("REWARD_SHAPE") or "paper"

    def _health_by_step(self, records) -> dict[int, dict[str, Any]]:
        return {
            step: dict(row.get("data") or {})
            for step, row in self.health_attempts(
                records, allow_audit_errors=True
            ).items()
        }

    @staticmethod
    def _health_by_step_raw(records) -> dict[int, list[Mapping[str, Any]]]:
        by_step: dict[int, list[Mapping[str, Any]]] = {}
        for record in records:
            if record.get("step") is not None:
                by_step.setdefault(int(record["step"]), []).append(record)
        return by_step

    @staticmethod
    def health_attempts(
        records, *, allow_audit_errors: bool = False
    ) -> dict[int, Mapping[str, Any]]:
        """Keep only complete attempts; partial evidence is never a fallback."""
        selected = {}
        for step, attempts in AcceptanceEvaluator._health_by_step_raw(records).items():
            try:
                row, _ = HealthAttemptSelection().select(
                    attempts, allow_audit_errors=allow_audit_errors
                )
            except ValueError:
                continue
            selected[step] = row
        return selected

    @staticmethod
    def health_issues(records) -> tuple[dict[str, Any], ...]:
        """Report audit gaps and discarded attempts beside the selected rows."""
        issues: list[dict[str, Any]] = []
        for step, attempts in AcceptanceEvaluator._health_by_step_raw(records).items():
            try:
                row, discarded = HealthAttemptSelection().select(
                    attempts, allow_audit_errors=True
                )
            except ValueError as error:
                issues.append({
                    "step": step,
                    "attempt_id": None,
                    "kind": "selection_error",
                    "detail": str(error),
                })
                continue
            data = row.get("data") or {}
            if data.get("health/audit_error"):
                issues.append({
                    "step": step,
                    "attempt_id": HealthAttemptSelection().identify(row),
                    "kind": "audit_error",
                    "detail": str(data["health/audit_error"]),
                })
            issues.extend({
                "step": step,
                "attempt_id": item["attempt_id"],
                "kind": "discarded_attempt",
                "detail": str(item["reason"]),
            } for item in discarded)
        return tuple(issues)

    def _protocol_errors(
        self, environment: Mapping[str, str]
    ) -> list[str]:
        return [
            f"{key}={environment.get(key, '<missing>')}，应为 {expected}"
            for key, expected in self.EXPECTED_ENVIRONMENT.items()
            if environment.get(key) != expected
        ]

    def _health_complete(
        self, health: Mapping[int, Mapping[str, Any]]
    ) -> bool:
        return set(health) == set(self.EXPECTED_HEALTH_STEPS) and all(
            int(data.get("health/groups") or 0) == 500
            for data in health.values()
        )

    def _training(
        self,
        steps: Sequence[int],
        health: Mapping[int, Mapping[str, Any]],
        health_complete: bool,
        exit_code: int | None,
    ) -> CriterionResult:
        title = self.TITLES[0][1]
        if exit_code is not None and exit_code != 0:
            return self._result("training", title, "FAIL", f"退出码 {exit_code}。")
        expected = list(range(1, self.EXPECTED_STEPS + 1))
        if list(steps) != expected or exit_code != 0:
            evidence = (
                f"训练步 {len(steps)}/{self.EXPECTED_STEPS}；"
                f"退出码 {exit_code if exit_code is not None else '缺失'}。"
            )
            return self._result("training", title, "INCOMPLETE", evidence)
        if not health_complete:
            return self._result(
                "training", title, "INCOMPLETE", "固定 500 题健康点不完整。"
            )
        first = health[0]
        last = health[self.EXPECTED_HEALTH_STEPS[-1]]
        accuracy = self._change(first, last, "health/accuracy")
        reward = self._change(first, last, "health/reward_mean")
        if accuracy is None or reward is None:
            return self._result(
                "training", title, "INCOMPLETE", "首末准确率或奖励缺失。"
            )
        evidence = (
            f"退出码 0；{len(steps)}/{self.EXPECTED_STEPS} 步；"
            f"固定切片准确率 {accuracy[0]:.4f} -> {accuracy[1]:.4f}，"
            f"奖励 {reward[0]:.4f} -> {reward[1]:.4f}。"
        )
        status = "PASS" if accuracy[1] > accuracy[0] and reward[1] > reward[0] else "FAIL"
        return self._result("training", title, status, evidence)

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
        return CriterionResult(key, title, status, evidence)


class EvaluationEvaluator:
    """Checks the T8 summary seam for the complete paper evaluation protocol."""

    DATASETS = (
        "MATH-500",
        "Big-Math-Digits",
        "GSM8K",
        "GPQA",
        "CommonsenseQA",
        "HotPotQA",
        "SimpleQA",
        "TriviaQA",
    )

    def evaluate(
        self,
        payload: Mapping[str, Any],
        environment: Mapping[str, str],
    ) -> EvaluationResult:
        if not payload:
            return EvaluationResult(False, (), ("evaluation/summary.json 缺失。",))
        metadata = dict(payload.get("metadata") or {})
        rows = [dict(row) for row in payload.get("results") or []]
        errors: list[str] = []
        if metadata.get("training_run_name") != environment.get("RUN_NAME"):
            errors.append("评测没有绑定本运行的 RUN_NAME。")
        checkpoint_dir = str(metadata.get("checkpoint_dir") or "")
        expected_checkpoint_root = str(environment.get("CKPT_DIR") or "").rstrip("/")
        if (
            not expected_checkpoint_root
            or not checkpoint_dir.startswith(expected_checkpoint_root + "/")
        ):
            errors.append("评测 checkpoint 不在本运行的 CKPT_DIR 下。")
        if metadata.get("checkpoint_step") != int(
            environment.get("TOTAL_STEPS", "0")
        ):
            errors.append("评测 checkpoint_step 不是本运行最终训练步。")
        by_dataset = {str(row.get("dataset")): row for row in rows}
        if len(rows) != len(self.DATASETS) or set(by_dataset) != set(self.DATASETS):
            errors.append("八集结果不完整或含重复、未知数据集。")
        if any(int(row.get("n") or 0) <= 0 for row in rows):
            errors.append("至少一个评测集没有有效样本。")
        metric_keys = ("accuracy", "auroc", "brier_score", "ece")
        incomplete_metrics = [
            str(row.get("dataset"))
            for row in rows
            if any(row.get(key) is None for key in metric_keys)
        ]
        if incomplete_metrics:
            errors.append(
                "以下评测集缺少 Acc/AUROC/Brier score/ECE："
                + ", ".join(incomplete_metrics)
            )
        dataset_metadata = {
            str(item.get("name")): item
            for item in metadata.get("datasets") or []
        }
        if set(dataset_metadata) != set(self.DATASETS):
            errors.append("评测 metadata 的八集清单不完整。")
        limited = [
            name
            for name in self.DATASETS
            if "limit" not in dataset_metadata.get(name, {})
            or dataset_metadata[name].get("limit") is not None
        ]
        if limited:
            errors.append("评测缺少显式 limit: null 或仍带 limit：" + ", ".join(limited))
        generation = dict(metadata.get("generation") or {})
        expected_generation = {
            "temperature": 0.0,
            "max_tokens": 4096,
            "rubric_max_tokens": 512,
        }
        for key, expected in expected_generation.items():
            if generation.get(key) != expected:
                errors.append(f"评测 {key} 应为 {expected}。")
        models = [
            dict(model)
            for model in metadata.get("models") or []
            if model.get("name") == "rubric-rlcr"
        ]
        if len(models) != 1 or models[0].get("confidence_source") != "rubric":
            errors.append("评测模型或 rubric 置信度来源不匹配。")
        ordered = tuple(by_dataset[name] for name in self.DATASETS if name in by_dataset)
        return EvaluationResult(not errors, ordered, tuple(errors))


class RunReportBuilder:
    """Composes artifact reading and acceptance evaluation."""

    def __init__(
        self,
        reader: RunArtifactReader | None = None,
        evaluator: AcceptanceEvaluator | None = None,
        evaluation_evaluator: EvaluationEvaluator | None = None,
    ) -> None:
        self.reader = reader or RunArtifactReader()
        self.evaluator = evaluator or AcceptanceEvaluator()
        self.evaluation_evaluator = evaluation_evaluator or EvaluationEvaluator()

    def build(self, run_dir: Path) -> RunReport:
        environment = self.reader.environment(run_dir)
        raw_health = self.reader.health_metrics(run_dir)
        health_metrics = sorted(
            self.evaluator.health_attempts(
                raw_health, allow_audit_errors=True
            ).values(),
            key=lambda record: int(record.get("step") or 0),
        )
        health_issues = self.evaluator.health_issues(raw_health)
        criteria = self.evaluator.evaluate(
            environment=environment,
            training_metrics=self.reader.training_metrics(run_dir),
            health_metrics=health_metrics,
            reward_summary=self.reader.reward_summary(run_dir),
            exit_code=self.reader.exit_code(run_dir),
        )
        evaluation = self.evaluation_evaluator.evaluate(
            self.reader.evaluation_summary(run_dir), environment
        )
        # Report-only rows are shown and never gate, so the verdict reads the
        # gating statuses alone.
        statuses = {
            item.status
            for item in criteria
            if item.status != AcceptanceEvaluator.REPORT_ONLY
        }
        overall = (
            "FAIL"
            if "FAIL" in statuses
            else "PASS"
            if statuses == {"PASS"} and evaluation.complete
            else "INCOMPLETE"
        )
        return RunReport(
            run_name=environment.get("RUN_NAME", Path(run_dir).name),
            experiment_mode=environment.get("EXPERIMENT_MODE", "unknown"),
            environment=dict(environment),
            overall_status=overall,
            criteria=criteria,
            evaluation=evaluation,
            health=tuple(health_metrics),
            health_issues=health_issues,
            reward_summary=dict(self.reader.reward_summary(run_dir)),
        )


class HealthCurveWriter:
    """Writes dependency-free SVG curves for the fixed-slice health metrics."""

    METRICS = (
        ("health/auroc", "AUROC"),
        ("health/brier_score", "Brier score"),
        ("health/ece", "ECE"),
        ("health/parse_failure_rate_after", "parse failure after re-ask"),
        ("health/accuracy", "accuracy"),
        ("health/reward_mean", "reward"),
    )
    # The bimodal pilot criteria live in the reward diagnostics summary, one
    # value per training step, not in the health-metrics stream. The curve
    # writer draws them beside the health panels when the run is a bimodal arm.
    PILOT_METRICS = (
        ("pilot/gate_mean", "gate mean (bimodal pilot)"),
        ("pilot/low_confidence_accuracy", "low-confidence accuracy (bimodal)"),
    )
    PANEL_WIDTH = 470
    PANEL_HEIGHT = 215

    def write(
        self,
        run_dir: Path,
        health: Sequence[Mapping[str, Any]],
        pilot: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        records = list(health) + list(pilot)
        metrics = list(self.METRICS)
        if pilot:
            metrics.extend(self.PILOT_METRICS)
        height = 65 + self.PANEL_HEIGHT * ((len(metrics) + 1) // 2) + 10
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" '
            f'height="{height}" viewBox="0 0 960 {height}">',
            f'<rect width="960" height="{height}" fill="white"/>',
            '<text x="30" y="28" font-family="sans-serif" font-size="18">rubric-rlcr scorer health</text>',
        ]
        for index, (key, label) in enumerate(metrics):
            x = 45 + (index % 2) * self.PANEL_WIDTH
            y = 65 + (index // 2) * self.PANEL_HEIGHT
            lines.extend(self._panel(records, key, label, x, y))
        lines.append("</svg>")
        (Path(run_dir) / "health_curves.svg").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def pilot_records(
        self, summary: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Turn the per-step reward summary into curve records."""
        by_step = summary.get("by_step") or {}
        return [
            {
                "step": int(step),
                "data": {
                    "pilot/gate_mean": values.get("gate_mean"),
                    "pilot/low_confidence_accuracy": values.get(
                        "low_confidence_accuracy"
                    ),
                },
            }
            for step, values in sorted(by_step.items(), key=lambda item: int(item[0]))
        ]

    def _panel(
        self,
        health: Sequence[Mapping[str, Any]],
        key: str,
        label: str,
        x: int,
        y: int,
    ) -> list[str]:
        pairs = [
            (int(record["step"]), float((record.get("data") or {})[key]))
            for record in health
            if record.get("step") is not None
            and (record.get("data") or {}).get(key) is not None
        ]
        lines = [
            f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="14">{label}</text>',
            f'<line x1="{x}" y1="{y + 160}" x2="{x + 400}" y2="{y + 160}" stroke="#888"/>',
            f'<line x1="{x}" y1="{y + 20}" x2="{x}" y2="{y + 160}" stroke="#888"/>',
        ]
        if not pairs:
            lines.append(
                f'<text x="{x + 20}" y="{y + 90}" font-family="sans-serif" font-size="12">n/a</text>'
            )
            return lines
        values = [value for _, value in pairs]
        low = min(values)
        high = max(values)
        if low == high:
            padding = max(abs(low) * 0.05, 0.001)
            low -= padding
            high += padding
        last_step = max(1, max(step for step, _ in pairs))
        points = [
            (
                x + 400 * step / last_step,
                y + 160 - 140 * (value - low) / (high - low),
            )
            for step, value in pairs
        ]
        rendered = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
        lines.append(
            f'<polyline points="{rendered}" fill="none" stroke="#1769aa" stroke-width="2"/>'
        )
        lines.extend(
            [
                f'<text x="{x}" y="{y + 180}" font-family="sans-serif" font-size="11">step 0..{last_step}</text>',
                f'<text x="{x + 210}" y="{y + 180}" font-family="sans-serif" font-size="11">min {min(values):.4f}; max {max(values):.4f}</text>',
            ]
        )
        return lines


class RunReportWriter:
    """Writes the same report as JSON and reviewer-facing Markdown."""

    def __init__(self, curve_writer: HealthCurveWriter | None = None) -> None:
        self.curve_writer = curve_writer or HealthCurveWriter()

    def write(self, run_dir: Path, report: RunReport) -> None:
        run_dir = Path(run_dir)
        (run_dir / "report.json").write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / "report.md").write_text(
            self._markdown(report), encoding="utf-8"
        )
        pilot = (
            self.curve_writer.pilot_records(report.reward_summary)
            if AcceptanceEvaluator.reward_shape(report.environment)
            == AcceptanceEvaluator.BIMODAL_SHAPE
            else []
        )
        self.curve_writer.write(run_dir, report.health, pilot)

    def _arm_label(self, report: RunReport) -> str:
        arm = report.environment.get("REWARD_ARM") or ""
        if not arm:
            return ""
        shape = AcceptanceEvaluator.reward_shape(report.environment)
        return f"（{arm.upper()} 臂）"

    def _markdown(self, report: RunReport) -> str:
        shape = AcceptanceEvaluator.reward_shape(report.environment)
        arm = report.environment.get("REWARD_ARM") or ""
        lines = [
            f"# rubric-rlcr 主实验运行报告{self._arm_label(report)}",
            "",
            f"- 运行名：`{report.run_name}`",
            f"- 模式：`{report.experiment_mode}`",
            f"- 总体状态：**{report.overall_status}**",
        ]
        if arm:
            tau = report.environment.get("REWARD_TAU")
            tau_text = f"，τ = {tau}" if tau else ""
            lines.append(f"- 奖励臂：`{arm}`（形状 `{shape}`{tau_text}）")
        lines.append("")
        if report.experiment_mode != "full":
            lines.extend(
                [
                    "> 这不是完整 234 步实验；不能作为完整训练结论。",
                    "",
                ]
            )
        lines.extend(
            [
                "## 运行产物",
                "",
                "- [冻结配置](launch_env.txt)",
                "- [启动脚本](launch.sh)",
                "- [完整配方覆盖](recipe_overrides.txt)",
                "- [训练日志](train.log)",
                "- [训练指标](metrics.jsonl)",
                "- [健康原始指标](health_metrics.jsonl)",
                "- [奖励诊断汇总](reward_summary.json)",
                "- [八集评测原始结果](evaluation/summary.json)",
                f"- checkpoint 目录：`{report.environment.get('CKPT_DIR', '未记录')}`",
                "",
                "判据 1 比较固定 500 题切片的第 0 与第 230 步；不把短期趋势外推为完整训练结论。",
                "",
                (
                    "## 成立判据（含只报告行）"
                    if shape == AcceptanceEvaluator.BIMODAL_SHAPE
                    else "## 三条成立判据"
                ),
                "",
                "| 判据 | 状态 | 证据 |",
                "|---|---|---|",
            ]
        )
        lines.extend(
            f"| {item.title} | {item.status} | {item.evidence} |"
            for item in report.criteria
        )
        lines.extend(
            [
                "",
                "## 打分器健康记录",
                "",
                "![打分器健康曲线](health_curves.svg)",
                "",
                "| Step | n | AUROC | Brier score | ECE | Acc | Reward | 重问后失败率 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for record in report.health:
            data = record.get("data") or {}
            lines.append(
                f"| {record['step']} | {data.get('health/n', 'n/a')} | "
                f"{self._number(data.get('health/auroc'))} | "
                f"{self._number(data.get('health/brier_score'))} | "
                f"{self._number(data.get('health/ece'))} | "
                f"{self._number(data.get('health/accuracy'))} | "
                f"{self._number(data.get('health/reward_mean'))} | "
                f"{self._number(data.get('health/parse_failure_rate_after'))} |"
            )
        pilot_rows = self._pilot_rows(report)
        if pilot_rows:
            lines.extend(
                [
                    "",
                    "## pilot 判据（双峰臂，只报告）",
                    "",
                    "| Step | gate mean | low-confidence mass | low-confidence accuracy |",
                    "|---:|---:|---:|---:|",
                ]
            )
            lines.extend(
                f"| {row['step']} | {self._number(row.get('gate_mean'))} | "
                f"{self._number(row.get('low_confidence_mass'))} | "
                f"{self._number(row.get('low_confidence_accuracy'))} |"
                for row in pilot_rows
            )
        if report.health_issues:
            lines.extend(
                [
                    "",
                    "## 健康记录问题",
                    "",
                    "| Step | Attempt | Kind | Detail |",
                    "|---:|---|---|---|",
                ]
            )
            lines.extend(
                f"| {item['step']} | {item['attempt_id'] or 'n/a'} | "
                f"{item['kind']} | {item['detail']} |"
                for item in report.health_issues
            )
        lines.extend(
            [
                "",
                "## 八集全量评测",
                "",
                f"状态：**{'COMPLETE' if report.evaluation.complete else 'INCOMPLETE'}**",
                "",
            ]
        )
        lines.extend(f"- {error}" for error in report.evaluation.errors)
        if report.evaluation.errors:
            lines.append("")
        lines.extend(
            [
                "| Dataset | n | Acc | AUROC | Brier score | ECE |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report.evaluation.results:
            lines.append(
                f"| {row['dataset']} | {row['n']} | "
                f"{self._number(row.get('accuracy'))} | "
                f"{self._number(row.get('auroc'))} | "
                f"{self._number(row.get('brier_score'))} | "
                f"{self._number(row.get('ece'))} |"
            )
        lines.append("")
        return "\n".join(lines)

    def _pilot_rows(self, report: RunReport) -> list[dict[str, Any]]:
        if (
            AcceptanceEvaluator.reward_shape(report.environment)
            != AcceptanceEvaluator.BIMODAL_SHAPE
        ):
            return []
        by_step = report.reward_summary.get("by_step") or {}
        return [
            {"step": int(step), **values}
            for step, values in sorted(
                by_step.items(), key=lambda item: int(item[0])
            )
        ]

    def _number(self, value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.4f}"


class RunReportGenerator:
    """Public application seam used by the command-line entry point."""

    def __init__(
        self,
        builder: RunReportBuilder | None = None,
        writer: RunReportWriter | None = None,
    ) -> None:
        self.builder = builder or RunReportBuilder()
        self.writer = writer or RunReportWriter()

    def generate(self, run_dir: Path) -> RunReport:
        report = self.builder.build(Path(run_dir))
        self.writer.write(Path(run_dir), report)
        return report
