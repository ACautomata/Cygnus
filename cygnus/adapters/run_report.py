"""Generate an auditable report from one rubric-rlcr run directory."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from cygnus.adapters.health_attempts import HealthAttemptSelectionService
from cygnus.evaluation.acceptance import MathRunAcceptance
from cygnus.evaluation.criteria import (
    CriterionResult,
    CriterionStatus,
    CriterionStatusPolicy,
)
from cygnus.evaluation.formatting import metric_format
from cygnus.evaluation.protocol import (
    EvaluationProtocol,
    ProtocolEvidence,
    ProtocolEvidenceCatalog,
)


class AcceptanceEvaluator:
    """Adapter-facing acceptance evaluation with saved health selection."""

    REPORT_ONLY = MathRunAcceptance.REPORT_ONLY
    BIMODAL_SHAPE = MathRunAcceptance.BIMODAL_SHAPE
    EXPECTED_HEALTH_STEPS = MathRunAcceptance.EXPECTED_HEALTH_STEPS
    EXPECTED_ENVIRONMENT = MathRunAcceptance.EXPECTED_ENVIRONMENT
    TITLES = MathRunAcceptance.TITLES

    def __init__(self, acceptance: MathRunAcceptance | None = None) -> None:
        self.acceptance = acceptance or MathRunAcceptance()

    @staticmethod
    def reward_shape(environment: Mapping[str, str]) -> str:
        return MathRunAcceptance.reward_shape(environment)

    def evaluate(
        self,
        environment: Mapping[str, str],
        training_metrics: Sequence[Mapping[str, Any]],
        health_metrics: Sequence[Mapping[str, Any]],
        reward_summary: Mapping[str, Any],
        exit_code: int | None,
    ) -> tuple[CriterionResult, ...]:
        return self.acceptance.evaluate(
            environment,
            training_metrics,
            health_metrics,
            reward_summary,
            exit_code,
        )

    @staticmethod
    def health_attempts(
        records: Sequence[Mapping[str, Any]],
        *,
        allow_audit_errors: bool = False,
    ) -> dict[int, Mapping[str, Any]]:
        selected = HealthAttemptSelectionService().select_records(
            records, allow_audit_errors=allow_audit_errors
        )
        return {
            step: item.aggregate
            for step, item in selected.items()
            if item.aggregate is not None
        }

    @staticmethod
    def health_issues(
        records: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], ...]:
        service = HealthAttemptSelectionService()
        selected = service.select_records(records, allow_audit_errors=True)
        return service.report_issues(selected)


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
        environment = self.environment(run_dir)
        step = environment.get("TOTAL_STEPS")
        return self._json(
            Path(run_dir) / "evaluation" / f"global_step_{step}" / "summary.json"
        )

    def evaluation_summary_digest(self, run_dir: Path) -> str | None:
        environment = self.environment(run_dir)
        step = environment.get("TOTAL_STEPS")
        path = (
            Path(run_dir) / "evaluation" / f"global_step_{step}" / "summary.json"
        )
        if not path.is_file():
            return None
        return hashlib.sha256(path.read_bytes()).hexdigest()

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


class PaperEvaluationProtocol:
    """Reference question counts for the complete eight-dataset protocol."""

    REFERENCE_PATH = (
        Path(__file__).resolve().parents[2]
        / "configs" / "eval" / "paper-reference.json"
    )

    def __init__(self, reference_path: Path | None = None) -> None:
        path = Path(reference_path or self.REFERENCE_PATH)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            counts = {
                str(item["name"]): int(item["n"])
                for item in payload["datasets"]
            }
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(
                f"invalid paper evaluation reference: {path}: {error}"
            ) from error
        if len(counts) != 8 or len(counts) != len(payload["datasets"]):
            raise ValueError(
                "paper evaluation reference must name eight unique datasets"
            )
        if any(count <= 0 for count in counts.values()):
            raise ValueError("paper evaluation reference counts must be positive")
        self.expected_counts = counts

    def errors(self, rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
        errors = []
        if set(row.get("dataset") for row in rows) != set(self.expected_counts):
            errors.append("八集结果不完整或含重复、未知数据集。")
        if len(rows) != len(self.expected_counts):
            errors.append("评测结果必须恰好包含八集各一行，不能有重复行。")
        mismatched = [
            f"{name}={sorted({row.get('n') for row in rows if row.get('dataset') == name})}"
            f"，应为 {expected}"
            for name, expected in self.expected_counts.items()
            if any(
                row.get("dataset") == name and row.get("n") != expected
                for row in rows
            )
        ]
        if mismatched:
            errors.append(
                "评测题数与 paper-reference.json 不一致：" + "；".join(mismatched)
            )
        return tuple(errors)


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

    def __init__(
        self,
        protocol: PaperEvaluationProtocol | None = None,
        protocol_evidence: Sequence[ProtocolEvidence] = (),
        rubric_max_tokens: int = 512,
    ) -> None:
        if (
            isinstance(rubric_max_tokens, bool)
            or not isinstance(rubric_max_tokens, int)
            or rubric_max_tokens <= 0
        ):
            raise ValueError(
                f"rubric_max_tokens must be a positive integer, got {rubric_max_tokens!r}"
            )
        self.rubric_max_tokens = rubric_max_tokens
        self.protocol = protocol or PaperEvaluationProtocol()
        self.DATASET_SIZES = self.protocol.expected_counts
        self.protocol_rules = EvaluationProtocol()
        self.protocol_evidence = ProtocolEvidenceCatalog(protocol_evidence)
        if tuple(self.protocol.expected_counts) != self.DATASETS:
            raise ValueError(
                "paper evaluation reference does not match the eight required datasets"
            )

    def evaluate(
        self,
        payload: Mapping[str, Any],
        environment: Mapping[str, str],
        summary_sha256: str | None = None,
    ) -> EvaluationResult:
        if not payload:
            step = environment.get("TOTAL_STEPS", "unknown")
            return EvaluationResult(False, (), (f"evaluation/global_step_{step}/summary.json 缺失。",))
        metadata = dict(payload.get("metadata") or {})
        rows = [dict(row) for row in payload.get("results") or []]
        errors: list[str] = []
        if metadata.get("training_run_name") != environment.get("RUN_NAME"):
            errors.append("评测没有绑定本运行的 RUN_NAME。")
        checkpoint_dir = str(metadata.get("checkpoint_dir") or "")
        expected_checkpoint = str(
            Path(environment.get("CKPT_DIR", ""))
            / f"global_step_{environment.get('TOTAL_STEPS', '0')}"
            / "actor" / "huggingface"
        )
        if (
            not environment.get("CKPT_DIR")
            or Path(checkpoint_dir).resolve() != Path(expected_checkpoint).resolve()
        ):
            errors.append("评测 checkpoint 不在本运行的 CKPT_DIR 下。")
        if metadata.get("checkpoint_step") != int(
            environment.get("TOTAL_STEPS", "0")
        ):
            errors.append("评测 checkpoint_step 不是本运行最终训练步。")
        by_dataset = {str(row.get("dataset")): row for row in rows}
        errors.extend(self.protocol.errors(rows))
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
            "rubric_max_tokens": self.rubric_max_tokens,
        }
        for key, expected in expected_generation.items():
            if generation.get(key) != expected:
                errors.append(f"评测 {key} 应为 {expected}。")
        try:
            self.protocol_rules.resolve_max_model_len(
                "rubric-rlcr",
                metadata,
                summary_sha256,
                self.protocol_evidence,
            )
        except ValueError as error:
            errors.append(str(error))
        try:
            self.protocol_rules.validate_judge("rubric-rlcr", metadata)
        except ValueError as error:
            errors.append(str(error))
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
        evaluator: MathRunAcceptance | None = None,
        evaluation_evaluator: EvaluationEvaluator | None = None,
        selection: HealthAttemptSelectionService | None = None,
    ) -> None:
        self.reader = reader or RunArtifactReader()
        self.evaluator = evaluator or MathRunAcceptance()
        self.status_policy = CriterionStatusPolicy()
        self.evaluation_evaluator = evaluation_evaluator or EvaluationEvaluator()
        self.selection = selection or HealthAttemptSelectionService()

    def build(self, run_dir: Path) -> RunReport:
        environment = self.reader.environment(run_dir)
        raw_health = self.reader.health_metrics(run_dir)
        selected = self.selection.select_records(
            raw_health, allow_audit_errors=True
        )
        health_metrics = sorted(
            (
                dict(item.aggregate)
                for item in selected.values()
                if item.aggregate is not None
            ),
            key=lambda record: int(record.get("step") or 0),
        )
        health_issues = self.selection.report_issues(selected)
        reward_summary = self.reader.reward_summary(run_dir)
        criteria = self.evaluator.evaluate(
            environment=environment,
            training_metrics=self.reader.training_metrics(run_dir),
            health_metrics=health_metrics,
            reward_summary=reward_summary,
            exit_code=self.reader.exit_code(run_dir),
        )
        evaluation = self.evaluation_evaluator.evaluate(
            self.reader.evaluation_summary(run_dir),
            environment,
            self.reader.evaluation_summary_digest(run_dir),
        )
        overall = self.status_policy.overall_status(
            [item.status for item in criteria], evaluation.complete
        ).value
        return RunReport(
            run_name=environment.get("RUN_NAME", Path(run_dir).name),
            experiment_mode=environment.get("EXPERIMENT_MODE", "unknown"),
            environment=dict(environment),
            overall_status=overall,
            criteria=criteria,
            evaluation=evaluation,
            health=tuple(health_metrics),
            health_issues=health_issues,
            reward_summary=dict(reward_summary),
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
                f"- [八集评测原始结果](evaluation/global_step_{report.environment.get('TOTAL_STEPS', '未记录')}/summary.json)",
                f"- checkpoint 目录：`{report.environment.get('CKPT_DIR', '未记录')}`",
                "",
                "判据 1 检查全部 234 步训练指标与 24 个健康点的全部轨迹，包括趋势与回撤；不把短期趋势外推为完整训练结论。",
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
                "| Step | n | health/error_count | AUROC | Brier score | ECE | Acc | Reward | 重问后失败率 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for record in report.health:
            data = record.get("data") or {}
            lines.append(
                f"| {record['step']} | {data.get('health/n', 'n/a')} | "
                f"{data.get('health/error_count', 0)} | "
                f"{metric_format.precise_metric(data.get('health/auroc'))} | "
                f"{metric_format.precise_metric(data.get('health/brier_score'))} | "
                f"{metric_format.precise_metric(data.get('health/ece'))} | "
                f"{metric_format.precise_metric(data.get('health/accuracy'))} | "
                f"{metric_format.precise_metric(data.get('health/reward_mean'))} | "
                f"{metric_format.precise_metric(data.get('health/parse_failure_rate_after'))} |"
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
                "| Dataset | n | Acc | AUROC | Brier score | ECE | Parse failures | Reasks | Judge parse failures |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report.evaluation.results:
            lines.append(
                f"| {row['dataset']} | {row['n']} | "
                f"{metric_format.precise_metric(row.get('accuracy'))} | "
                f"{metric_format.precise_metric(row.get('auroc'))} | "
                f"{metric_format.precise_metric(row.get('brier_score'))} | "
                f"{metric_format.precise_metric(row.get('ece'))} | "
                f"{row.get('parse_failures', 0)} | "
                f"{row.get('reask_count', 0)} | "
                f"{row.get('judge_parse_failures', 0)} |"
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
        protocol_evidence: Sequence[ProtocolEvidence] = (),
    ) -> None:
        self.builder = builder or RunReportBuilder(
            evaluation_evaluator=EvaluationEvaluator(
                protocol_evidence=protocol_evidence
            )
        )
        self.writer = writer or RunReportWriter()

    def generate(self, run_dir: Path) -> RunReport:
        report = self.builder.build(Path(run_dir))
        self.writer.write(Path(run_dir), report)
        return report
