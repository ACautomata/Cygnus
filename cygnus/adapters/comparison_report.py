"""Cross-stack T11 comparison report combining full summaries and T10 evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

from cygnus.adapters.paper_comparison import (
    EvaluationSummary,
    PaperComparison,
    PaperReference,
    RUBRIC_RLCR_MODEL,
)
from cygnus.adapters.math500_diagnostics import Math500DiagnosticsLoader
from cygnus.evaluation.criteria import (
    CriterionResult,
    CriterionStatus,
    CriterionStatusPolicy,
)
from cygnus.evaluation.diagnosis import DifferenceDiagnosisPolicy, Math500Diagnostics
from cygnus.evaluation.formatting import MetricFormat
from cygnus.evaluation.hypothesis import HypothesisVerdictPolicy
from cygnus.evaluation.protocol import (
    EvaluationProtocol,
    ProtocolEvidence,
    ProtocolEvidenceCatalog,
)


T10CriterionEvidence = CriterionResult


@dataclass(frozen=True)
class T10AcceptanceEvidence:
    """The T10 run's three acceptance criteria read from report.json."""

    run_name: str
    experiment_mode: str
    overall_status: str
    criteria: tuple[CriterionResult, ...]
    evaluation_complete: bool
    source_path: Path

    REQUIRED_CRITERIA: ClassVar[tuple[str, ...]] = ("training", "auroc", "parse")

    @classmethod
    def load(cls, path: Path) -> T10AcceptanceEvidence:
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except OSError as error:
            raise ValueError(
                f"{source}: cannot read T10 report: {error.strerror or error}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source}: invalid JSON at line {error.lineno} column {error.colno}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(f"{source}: T10 report must be a JSON object")
        run_name = payload.get("run_name")
        if not isinstance(run_name, str) or not run_name.strip():
            raise ValueError(f"{source}: T10 report run_name is missing")
        raw_criteria = payload.get("criteria")
        if not isinstance(raw_criteria, list) or not raw_criteria:
            raise ValueError(f"{source}: T10 report criteria are missing")
        criteria = tuple(
            CriterionResult.from_dict(item, f"{source}")
            for item in raw_criteria
            if isinstance(item, Mapping)
        )
        if len(criteria) != len(raw_criteria):
            raise ValueError(f"{source}: T10 report criterion must be an object")
        by_id = {item.criterion_id: item for item in criteria}
        if len(by_id) != len(criteria):
            raise ValueError(f"{source}: duplicate T10 criterion_id")
        missing = sorted(set(cls.REQUIRED_CRITERIA) - set(by_id))
        if missing:
            raise ValueError(
                f"{source}: T10 report is missing criteria: {', '.join(missing)}"
            )
        evaluation = payload.get("evaluation")
        evaluation_complete = (
            evaluation.get("complete") is True
            if isinstance(evaluation, Mapping)
            else False
        )
        ordered = tuple(by_id[key] for key in cls.REQUIRED_CRITERIA)
        overall_status = str(payload.get("overall_status") or "INCOMPLETE")
        try:
            CriterionStatus(overall_status)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{source}: invalid T10 overall_status {overall_status!r}"
            ) from error
        expected_overall = cls.expected_overall_status(ordered, evaluation_complete)
        if overall_status != expected_overall:
            raise ValueError(
                f"{source}: T10 overall_status {overall_status!r} disagrees with "
                f"criteria/evaluation (expected {expected_overall!r})"
            )
        return cls(
            run_name=run_name,
            experiment_mode=str(payload.get("experiment_mode") or "unknown"),
            overall_status=overall_status,
            criteria=ordered,
            evaluation_complete=evaluation_complete,
            source_path=source,
        )

    @classmethod
    def expected_overall_status(
        cls,
        criteria: tuple[CriterionResult, ...],
        evaluation_complete: bool,
    ) -> str:
        return CriterionStatusPolicy().overall_status(
            [item.status for item in criteria], evaluation_complete
        ).value


class CrossStackComparisonReport:
    """Renders the T11 comparison with explicit cross-stack attribution."""

    UPSTREAM_PROTOCOLS: ClassVar[Mapping[str, tuple[str, str]]] = {
        "RLCR-math": ("tabc", "response"),
        "RLVR-math": ("gen", "reask"),
    }

    def __init__(
        self,
        reference: PaperReference,
        protocol_evidence: Sequence[ProtocolEvidence] = (),
        math500_diagnostics: Path | Math500Diagnostics | None = None,
    ) -> None:
        self.comparison = PaperComparison(reference)
        self.protocol = EvaluationProtocol()
        self.protocol_evidence = ProtocolEvidenceCatalog(protocol_evidence)
        self.diagnosis_policy = DifferenceDiagnosisPolicy()
        self.verdict_policy = HypothesisVerdictPolicy()
        self.status_policy = CriterionStatusPolicy()
        if isinstance(math500_diagnostics, (str, Path)):
            self.diagnostics = Math500DiagnosticsLoader().load(
                Path(math500_diagnostics)
            )
        else:
            self.diagnostics = math500_diagnostics

    def validate_binding(
        self,
        results: Mapping[str, EvaluationSummary],
        t10_report: T10AcceptanceEvidence,
    ) -> None:
        """Bind all three arms to the paper eval protocol and T10 provenance."""
        for model_name, (
            prompt_name,
            confidence_source,
        ) in self.UPSTREAM_PROTOCOLS.items():
            upstream = results.get(model_name)
            if upstream is None:
                raise ValueError(f"T11 report requires the {model_name} full summary")
            upstream_metadata = upstream.metadata
            if upstream_metadata.get("training_run_name") is not None:
                raise ValueError(
                    f"{model_name} must be an upstream checkpoint without a "
                    f"local training_run_name, got "
                    f"{upstream_metadata.get('training_run_name')!r}"
                )
            self.validate_model_protocol(
                model_name, upstream, prompt_name, confidence_source
            )

        rubric = results.get(RUBRIC_RLCR_MODEL)
        if rubric is None:
            raise ValueError("T11 report requires the rubric-rlcr full summary")
        metadata = rubric.metadata
        run_name = metadata.get("training_run_name")
        if run_name != t10_report.run_name:
            raise ValueError(
                f"rubric-rlcr training_run_name {run_name!r} does not match "
                f"T10 report run_name {t10_report.run_name!r}"
            )
        if t10_report.experiment_mode != "full":
            raise ValueError(
                f"rubric-rlcr T10 experiment_mode {t10_report.experiment_mode!r} "
                "is not a complete full run"
            )
        step = metadata.get("checkpoint_step")
        if step != 234:
            raise ValueError(
                f"rubric-rlcr checkpoint_step {step!r} is not the final T10 step 234"
            )
        self.validate_model_protocol(
            RUBRIC_RLCR_MODEL, rubric, "gen", "rubric"
        )

    def validate_model_protocol(
        self,
        model_name: str,
        summary: EvaluationSummary,
        expected_prompt: str,
        expected_confidence_source: str,
    ) -> ProtocolEvidence | None:
        """Check one model's prompt, confidence source, and paper protocol."""
        return self.protocol.validate_model_protocol(
            model_name,
            summary.metadata,
            expected_prompt,
            expected_confidence_source,
            summary.source_sha256,
            self.protocol_evidence,
        )

    def legacy_protocol_evidence(
        self, results: Mapping[str, EvaluationSummary]
    ) -> list[ProtocolEvidence]:
        records = []
        for model_name in (*self.UPSTREAM_PROTOCOLS, RUBRIC_RLCR_MODEL):
            summary = results.get(model_name)
            if summary is None:
                continue
            generation = summary.metadata.get("generation")
            if isinstance(generation, Mapping) and "max_model_len" in generation:
                continue
            record = self.protocol_evidence.for_summary(summary.source_sha256)
            if record is not None:
                records.append(record)
        return records

    def measured_metrics(
        self, results: Mapping[str, EvaluationSummary]
    ) -> dict[str, dict[str, dict[str, float | None]]]:
        measured: dict[str, dict[str, dict[str, float | None]]] = {}
        for model_name, summary in results.items():
            measured[model_name] = {}
            for partition in ("id", "ood"):
                metrics = summary.averages[partition].metrics
                measured[model_name][partition] = {
                    "accuracy": metrics.accuracy,
                    "auroc": metrics.auroc,
                }
        return measured

    def paper_metrics(self) -> dict[str, dict[str, dict[str, float | None]]]:
        paper: dict[str, dict[str, dict[str, float | None]]] = {}
        for model_name, model in self.comparison.reference.models.items():
            paper[model_name] = {}
            for partition in ("id", "ood"):
                metrics = model.averages[partition]
                paper[model_name][partition] = {
                    "accuracy": metrics.accuracy,
                    "auroc": metrics.auroc,
                }
        return paper

    def diagnosis_payload(
        self, results: Mapping[str, EvaluationSummary]
    ) -> dict[str, Any]:
        math500_accuracy = {}
        for model_name, summary in results.items():
            row = summary.rows.get("MATH-500")
            math500_accuracy[model_name] = (
                row.metrics.accuracy if row is not None else None
            )
        return self.diagnosis_policy.build(
            self.measured_metrics(results),
            self.paper_metrics(),
            math500_accuracy,
            self.diagnostics,
        )

    def render(
        self,
        results: Mapping[str, EvaluationSummary],
        t10_report: T10AcceptanceEvidence,
    ) -> str:
        base = self.comparison.render(results)
        self.validate_binding(results, t10_report)
        lines = [
            "# T11 rubric-rlcr 跨训练栈对照报告",
            "",
            "## 比较性质与归因边界",
            "",
            "- rubric-rlcr 由**本框架训练**（verl + vLLM + FSDP2）。",
            "- RLCR-math 与 RLVR-math（标准 GRPO）来自**上游发布的 checkpoint**，"
            "由论文训练栈产出，仅使用本框架评测代码跑八集全量。",
            "- 本表是**跨训练栈比较，不是同栈对照**：基线与方法在不同训练栈上训练，"
            "分数差异混入了训练框架、数据管线和优化实现的差异，不能单独归因于置信度来源或奖励形式。",
            "- **同栈对照未运行**：原计划在本框架内重跑标准 GRPO 与 RLCR 各 234 步已按 "
            "2026-12-13 决定暂停，推迟到后续工作。",
            "",
            "## 每模型运行溯源",
            "",
            "| 模型 | 训练来源 | 训练运行名 | Checkpoint 路径 | Step | 置信度来源 |",
            "|---|---|---|---|---:|---|",
        ]
        for model_name, summary in results.items():
            model_entry = summary.metadata["models"][0]
            if model_name == RUBRIC_RLCR_MODEL:
                origin = "本框架训练"
                run_name = str(t10_report.run_name)
                step = summary.metadata.get("checkpoint_step", "n/a")
            else:
                origin = "上游发布的 checkpoint"
                run_name = "上游发布（无本框架运行名）"
                step = "n/a"
            lines.append(
                f"| {model_name} | {origin} | `{run_name}` | "
                f"`{model_entry.get('model_id', 'n/a')}` | {step} | "
                f"`{model_entry.get('confidence_source', 'n/a')}` |"
            )
        evidence = self.legacy_protocol_evidence(results)
        if evidence:
            lines.extend(
                [
                    "",
                    "### 旧产物协议证据（protocol evidence）",
                    "",
                ]
            )
            for record in evidence:
                lines.append(
                    f"- summary `{record.summary_sha256}`, "
                    f"max_model_len={record.max_model_len}, "
                    f"source `{record.source}` "
                    f"(sha256 `{record.source_sha256}`)"
                )
        lines.extend(
            ["", base.rstrip("\n"), ""]
        )
        lines.extend(self.pipeline_validation(results))
        lines.extend(self.difference_diagnosis_section(results))
        lines.extend(self.criteria_section(t10_report))
        lines.extend(self.hypothesis_section(results, t10_report))
        return "\n".join(lines)

    def as_dict(
        self,
        results: Mapping[str, EvaluationSummary],
        t10_report: T10AcceptanceEvidence,
    ) -> dict[str, Any]:
        """Return the machine-auditable T11 report without any hardcoded metrics."""
        self.comparison.validate_counts(results)
        self.validate_binding(results, t10_report)
        evidence = self.calibration_evidence(results)
        verdict, reasons = self.hypothesis_verdict(t10_report, evidence)
        models = {}
        for model_name, summary in results.items():
            model_entry = summary.metadata["models"][0]
            is_rubric = model_name == RUBRIC_RLCR_MODEL
            models[model_name] = {
                "origin": (
                    "cygnus_trained" if is_rubric else "upstream_checkpoint"
                ),
                "training_run_name": (
                    t10_report.run_name if is_rubric else None
                ),
                "checkpoint_path": model_entry.get("model_id"),
                "checkpoint_step": (
                    summary.metadata.get("checkpoint_step") if is_rubric else None
                ),
                "confidence_source": model_entry.get("confidence_source"),
                "averages": {
                    partition: {
                        "datasets": summary.averages[partition].datasets,
                        "accuracy": summary.averages[partition].metrics.accuracy,
                        "auroc": summary.averages[partition].metrics.auroc,
                        "brier_score": summary.averages[partition].metrics.brier_score,
                        "ece": summary.averages[partition].metrics.ece,
                    }
                    for partition in ("id", "ood")
                },
            }
        return {
            "schema_version": 1,
            "comparison_scope": (
                "跨训练栈比较，不是同栈对照：rubric-rlcr 由本框架训练，"
                "RLCR-math 与 RLVR-math 来自上游发布的 checkpoint。"
            ),
            "same_stack_control_run": False,
            "attribution_note": (
                "同栈对照未运行；基线来自上游训练栈，方法来自本框架，"
                "管线与训练栈差异未完全归因，不能将分数差异单独归因于方法本身。"
            ),
            "t10_run_name": t10_report.run_name,
            "t10_report_path": str(t10_report.source_path),
            "t10_overall_status": t10_report.overall_status,
            "t10_evaluation_complete": t10_report.evaluation_complete,
            "t10_criteria": [item.as_dict() for item in t10_report.criteria],
            "models": models,
            "protocol_evidence": self.protocol_evidence.describe(
                self.legacy_protocol_evidence(results)
            ),
            "difference_diagnosis": self.diagnosis_payload(results),
            "calibration_evidence": evidence,
            "hypothesis_verdict": verdict,
            "hypothesis_reasons": reasons,
        }

    def metric_values(
        self, summary: EvaluationSummary
    ) -> dict[str, dict[str, float | None]]:
        return {
            partition: {
                metric: getattr(summary.averages[partition].metrics, metric)
                for metric in HypothesisVerdictPolicy.METRICS
            }
            for partition in HypothesisVerdictPolicy.PARTITIONS
        }

    def calibration_evidence(
        self, results: Mapping[str, EvaluationSummary]
    ) -> dict[str, Any]:
        """Compare rubric-rlcr against upstream RLCR-math on ID and OOD averages."""
        return self.verdict_policy.calibration_evidence(
            self.metric_values(results[RUBRIC_RLCR_MODEL]),
            self.metric_values(results["RLCR-math"]),
        )

    def hypothesis_verdict(
        self,
        t10_report: T10AcceptanceEvidence,
        evidence: Mapping[str, Any],
    ) -> tuple[str, list[str]]:
        """Decide SUPPORTED / REFUTED / INSUFFICIENT_DATA from real artifacts."""
        return self.verdict_policy.verdict(
            t10_report.criteria,
            t10_report.evaluation_complete,
            evidence,
        )

    def hypothesis_section(
        self,
        results: Mapping[str, EvaluationSummary],
        t10_report: T10AcceptanceEvidence,
    ) -> list[str]:
        verdict, reasons = self.hypothesis_verdict(
            t10_report, self.calibration_evidence(results)
        )
        label = {
            "SUPPORTED": "成立（SUPPORTED）",
            "REFUTED": "不成立（REFUTED）",
            "INSUFFICIENT_DATA": "数据不足（INSUFFICIENT_DATA）",
        }[verdict]
        lines = [
            "## Spec 假设结论",
            "",
            f"**{label}**",
            "",
            "判定依据：",
        ]
        lines.extend(f"- {reason}" for reason in reasons)
        lines.extend(
            [
                "",
                "> 归因限制：这是跨训练栈比较，不是同栈对照。基线来自上游训练，"
                "方法来自本框架；同栈对照未运行，训练框架与管线差异未完全归因，"
                "上述结论不能外推为同栈消融结论。",
                "",
            ]
        )
        return lines

    def pipeline_validation(
        self, results: Mapping[str, EvaluationSummary]
    ) -> list[str]:
        """Compare upstream checkpoints against the paper's Table 1(b) averages."""
        lines = [
            "## 管线校验：本框架 vs 论文 Table 1(b)",
            "",
            "差异（Δ）= 本框架实测 − 论文值。AUROC 差异超过 0.05 或准确率差异超过 "
            "5.00 个百分点时，不能默认指标实现与论文完全对齐，需结合解码参数、"
            "judge 判定与数据版本排查；即使差异较小，跨栈结论仍受训练栈差异限制。",
            "",
        ]
        violations = self.diagnosis_policy.pipeline_violations(
            self.measured_metrics(results), self.paper_metrics()
        )
        if violations:
            details = []
            for item in violations:
                if item["metric"] == "accuracy":
                    details.append(
                        f"{item['model']} {item['partition'].upper()} accuracy "
                        f"Δ {item['delta_pp']:+.2f} pp"
                    )
                else:
                    details.append(
                        f"{item['model']} {item['partition'].upper()} auroc "
                        f"Δ {item['delta']:+.4f}"
                    )
            lines.extend(
                [
                    "触发差异阈值："
                    + "；".join(details)
                    + "。排查结论见下一节。",
                    "",
                ]
            )
        lines.extend(
            [
                "| 模型 | 分区 | 论文 Acc (%) | 实测 Acc (%) | Δ Acc (pp) | "
                "论文 AUROC | 实测 AUROC | Δ AUROC |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name in ("RLCR-math", "RLVR-math"):
            reference_model = self.comparison.reference.models[model_name]
            measured = results[model_name].averages
            for partition, label in (("id", "ID average"), ("ood", "OOD average")):
                paper = reference_model.averages[partition]
                actual = measured[partition].metrics
                lines.append(
                    f"| {model_name} | {label} | "
                    f"{MetricFormat.percent(paper.accuracy)} | "
                    f"{MetricFormat.percent(actual.accuracy)} | "
                    f"{MetricFormat.signed_percentage_points(actual.accuracy, paper.accuracy)} | "
                    f"{MetricFormat.metric(paper.auroc)} | "
                    f"{MetricFormat.precise_metric(actual.auroc)} | "
                    f"{MetricFormat.signed_metric(actual.auroc, paper.auroc)} |"
                )
        lines.append("")
        return lines

    def difference_diagnosis_section(
        self, results: Mapping[str, EvaluationSummary]
    ) -> list[str]:
        diagnosis = self.diagnosis_payload(results)
        lines = [
            "## 差异排查结论",
            "",
            f"诊断状态：`{diagnosis['status']}`",
            "",
        ]
        violations = diagnosis["pipeline_violations"]
        if violations:
            lines.extend(
                [
                    "### 触发阈值的管线差异",
                    "",
                    "| 模型 | 分区 | 指标 | 论文值 | 实测值 | 差异 | 阈值 |",
                    "|---|---|---|---:|---:|---:|---:|",
                ]
            )
            for item in violations:
                if item["metric"] == "accuracy":
                    lines.append(
                        f"| {item['model']} | {item['partition'].upper()} | "
                        f"accuracy | "
                        f"{MetricFormat.precise_metric(item['paper_value'])} | "
                        f"{MetricFormat.precise_metric(item['measured_value'])} | "
                        f"{MetricFormat.signed_percentage_points(item['measured_value'], item['paper_value'])} pp | "
                        f"{MetricFormat.metric(item['threshold_pp'])} pp |"
                    )
                else:
                    lines.append(
                        f"| {item['model']} | {item['partition'].upper()} | "
                        f"auroc | "
                        f"{MetricFormat.precise_metric(item['paper_value'])} | "
                        f"{MetricFormat.precise_metric(item['measured_value'])} | "
                        f"{MetricFormat.signed_metric(item['measured_value'], item['paper_value'])} | "
                        f"{MetricFormat.metric(item['threshold'])} |"
                    )
            lines.append("")
        if diagnosis["rejudge"]:
            lines.extend(
                [
                    "### MATH-500 判分复算审计",
                    "",
                    "| 模型 | n | 上游保存 Acc | Cygnus 复算 Acc | 标签差异 | 验证异常 |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for item in diagnosis["rejudge"]:
                lines.append(
                    f"| {item['model']} | {item['n']} | "
                    f"{MetricFormat.precise_metric(item['stored_accuracy'])} | "
                    f"{MetricFormat.precise_metric(item['recomputed_accuracy'])} | "
                    f"{item['label_differences']} | "
                    f"{item['verification_errors']} |"
                )
            lines.append("")
        if diagnosis["degeneracy"]:
            lines.extend(
                [
                    "### MATH-500 重复生成退化审计",
                    "",
                    "| 模型 | n | ge_8 | ge_20 | 最长连续 runs | 差距占比 | 分类 |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for item in diagnosis["degeneracy"]:
                share = (
                    "n/a"
                    if item["gap_share"] is None
                    else f"{item['gap_share']:.1%}"
                )
                lines.append(
                    f"| {item['model']} | {item['n']} | "
                    f"{item['consecutive_word_run_ge_8']} | "
                    f"{item['consecutive_word_run_ge_20']} | "
                    f"{item['max_consecutive_word_run']} | {share} | "
                    f"{item['share_classification']} |"
                )
            lines.append("")
        lines.extend(["### 规则结论", ""])
        for item in diagnosis["conclusions"]:
            lines.append(f"- `{item['id']}`：{item['finding']}")
            for basis in item["basis"]:
                lines.append(f"  - 依据：{basis}")
        lines.extend(["", "### 归因边界", ""])
        lines.extend(
            f"- {item}" for item in diagnosis["attribution_boundary"]
        )
        if diagnosis["limitations"]:
            lines.extend(f"- {item}" for item in diagnosis["limitations"])
        if diagnosis["sources"]:
            lines.extend(["", "### 诊断产物来源", ""])
            for source in diagnosis["sources"]:
                lines.append(
                    f"- `{source['path']}` (sha256 `{source['sha256']}`)"
                )
        lines.append("")
        return lines

    def criteria_section(self, t10_report: T10AcceptanceEvidence) -> list[str]:
        lines = [
            "## T10 主实验三条成立判据",
            "",
            f"T10 运行 `{t10_report.run_name}` 总体状态：**{t10_report.overall_status}**"
            f"（八集评测完整：{'是' if t10_report.evaluation_complete else '否'}）。",
            "",
            "| 判据 ID | 判据 | 状态 | 证据 |",
            "|---|---|---|---|",
        ]
        for item in t10_report.criteria:
            lines.append(
                f"| {item.criterion_id} | {item.title} | {item.status} | {item.evidence} |"
            )
        lines.append("")
        return lines
