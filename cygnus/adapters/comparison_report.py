"""Cross-stack T11 comparison report combining full summaries and T10 evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Mapping

from cygnus.adapters.paper_comparison import (
    EvaluationSummary,
    PaperComparison,
    PaperReference,
    RUBRIC_RLCR_MODEL,
)


@dataclass(frozen=True)
class T10CriterionEvidence:
    """One audited T10 acceptance criterion from report.json."""

    criterion_id: str
    title: str
    status: str
    evidence: str

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, object], context: str
    ) -> T10CriterionEvidence:
        criterion_id = payload.get("criterion_id")
        status = payload.get("status")
        if not isinstance(criterion_id, str) or not criterion_id:
            raise ValueError(f"{context}: criterion_id must be a non-empty string")
        if status not in {"PASS", "FAIL", "INCOMPLETE"}:
            raise ValueError(
                f"{context}: criterion {criterion_id} has invalid status {status!r}"
            )
        return cls(
            criterion_id=criterion_id,
            title=str(payload.get("title") or criterion_id),
            status=status,
            evidence=str(payload.get("evidence") or ""),
        )


@dataclass(frozen=True)
class T10AcceptanceEvidence:
    """The T10 run's three acceptance criteria read from report.json."""

    run_name: str
    experiment_mode: str
    overall_status: str
    criteria: tuple[T10CriterionEvidence, ...]
    evaluation_complete: bool
    source_path: Path

    REQUIRED_CRITERIA: ClassVar[tuple[str, ...]] = ("training", "auroc", "parse")
    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset(
        {"PASS", "FAIL", "INCOMPLETE"}
    )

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
            T10CriterionEvidence.from_dict(item, f"{source}")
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
        if overall_status not in cls.VALID_STATUSES:
            raise ValueError(
                f"{source}: invalid T10 overall_status {overall_status!r}"
            )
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
        criteria: tuple[T10CriterionEvidence, ...],
        evaluation_complete: bool,
    ) -> str:
        statuses = {item.status for item in criteria}
        if "FAIL" in statuses:
            return "FAIL"
        if statuses == {"PASS"} and evaluation_complete:
            return "PASS"
        return "INCOMPLETE"


class CrossStackComparisonReport:
    """Renders the T11 comparison with explicit cross-stack attribution."""

    UPSTREAM_PROTOCOLS: ClassVar[Mapping[str, tuple[str, str]]] = {
        "RLCR-math": ("tabc", "response"),
        "RLVR-math": ("gen", "reask"),
    }

    def __init__(self, reference: PaperReference) -> None:
        self.comparison = PaperComparison(reference)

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
                model_name, upstream_metadata, prompt_name, confidence_source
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
            RUBRIC_RLCR_MODEL, metadata, "gen", "rubric"
        )

    @staticmethod
    def validate_model_protocol(
        model_name: str,
        metadata: Mapping[str, object],
        expected_prompt: str,
        expected_confidence_source: str,
    ) -> None:
        """Check one model's prompt, confidence source, and greedy decoding."""
        model_entry = metadata["models"][0]
        if model_entry.get("prompt_name") != expected_prompt:
            raise ValueError(
                f"{model_name} prompt_name must be {expected_prompt!r}, got "
                f"{model_entry.get('prompt_name')!r}"
            )
        if model_entry.get("confidence_source") != expected_confidence_source:
            raise ValueError(
                f"{model_name} confidence_source must be "
                f"{expected_confidence_source!r}, got "
                f"{model_entry.get('confidence_source')!r}"
            )
        if not str(model_entry.get("model_id") or "").strip():
            raise ValueError(f"{model_name} checkpoint path (model_id) is missing")
        generation = metadata.get("generation")
        if not isinstance(generation, Mapping):
            raise ValueError(f"{model_name} generation metadata must be an object")
        if (
            generation.get("temperature") != 0.0
            or generation.get("max_tokens") != 4096
        ):
            raise ValueError(
                f"{model_name} evaluation requires greedy decoding "
                "(temperature=0.0) and max_tokens=4096"
            )
        max_model_len = generation.get("max_model_len")
        if max_model_len is not None:
            if isinstance(max_model_len, bool) or not isinstance(max_model_len, int):
                raise ValueError(
                    f"{model_name} max_model_len must be an integer, got "
                    f"{max_model_len!r}"
                )
            if max_model_len < 12288:
                raise ValueError(
                    f"{model_name} max_model_len {max_model_len} is below 12288"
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
        lines.extend(
            ["", base.rstrip("\n"), ""]
        )
        lines.extend(self.pipeline_validation(results))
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
            "t10_criteria": [
                {
                    "criterion_id": item.criterion_id,
                    "title": item.title,
                    "status": item.status,
                    "evidence": item.evidence,
                }
                for item in t10_report.criteria
            ],
            "models": models,
            "calibration_evidence": evidence,
            "hypothesis_verdict": verdict,
            "hypothesis_reasons": reasons,
        }

    def calibration_evidence(
        self, results: Mapping[str, EvaluationSummary]
    ) -> dict[str, Any]:
        """Compare rubric-rlcr against upstream RLCR-math on ID and OOD averages."""
        rubric = results[RUBRIC_RLCR_MODEL].averages
        rlcr = results["RLCR-math"].averages
        evidence: dict[str, Any] = {}
        for partition in ("id", "ood"):
            evidence[partition] = {}
            for metric in ("auroc", "brier_score"):
                rubric_value = getattr(rubric[partition].metrics, metric)
                rlcr_value = getattr(rlcr[partition].metrics, metric)
                if rubric_value is None or rlcr_value is None:
                    evidence[partition][metric] = {
                        "rubric_rlcr": rubric_value,
                        "upstream_rlcr": rlcr_value,
                        "delta": None,
                        "beats_upstream_rlcr": None,
                        "worse_than_upstream_rlcr": None,
                    }
                    continue
                delta = rubric_value - rlcr_value
                better = delta > 0 if metric == "auroc" else delta < 0
                worse = delta < 0 if metric == "auroc" else delta > 0
                evidence[partition][metric] = {
                    "rubric_rlcr": rubric_value,
                    "upstream_rlcr": rlcr_value,
                    "delta": delta,
                    "beats_upstream_rlcr": better,
                    "worse_than_upstream_rlcr": worse,
                }
        return evidence

    def hypothesis_verdict(
        self,
        t10_report: T10AcceptanceEvidence,
        evidence: Mapping[str, Any],
    ) -> tuple[str, list[str]]:
        """Decide SUPPORTED / REFUTED / INSUFFICIENT_DATA from real artifacts."""
        failed = [
            item.criterion_id
            for item in t10_report.criteria
            if item.status == "FAIL"
        ]
        if failed:
            return "REFUTED", [
                "T10 成立判据未通过：" + ", ".join(failed)
            ]

        missing = [
            f"{partition.upper()} {metric}"
            for partition, metrics in evidence.items()
            for metric, item in metrics.items()
            if item["rubric_rlcr"] is None or item["upstream_rlcr"] is None
        ]
        incomplete = [
            item.criterion_id
            for item in t10_report.criteria
            if item.status == "INCOMPLETE"
        ]
        insufficient_reasons = []
        if incomplete:
            insufficient_reasons.append(
                "T10 成立判据证据不完整：" + ", ".join(incomplete)
            )
        if not t10_report.evaluation_complete:
            insufficient_reasons.append("T10 report.json 的八集评测未标记为 complete")
        if missing:
            insufficient_reasons.append(
                "校准指标未定义（可能因单一类别或无有效样本）：" + ", ".join(missing)
            )
        if insufficient_reasons:
            return "INSUFFICIENT_DATA", insufficient_reasons

        worse = [
            f"{partition.upper()} {metric}"
            for partition, metrics in evidence.items()
            for metric, item in metrics.items()
            if item["worse_than_upstream_rlcr"] is True
        ]
        if worse:
            return "REFUTED", [
                "rubric-rlcr 校准指标劣于上游 RLCR-math：" + ", ".join(worse)
            ]

        strictly_better = [
            f"{partition.upper()} {metric}"
            for partition, metrics in evidence.items()
            for metric, item in metrics.items()
            if item["beats_upstream_rlcr"] is True
        ]
        reasons = [
            "T10 三条成立判据全部 PASS，且八集评测完整。",
            "rubric-rlcr 的 ID 与 OOD 平均 AUROC 均不低于上游 RLCR-math，"
            "Brier score 均不高于上游 RLCR-math。",
        ]
        if strictly_better:
            reasons.append("严格更优项：" + ", ".join(strictly_better) + "。")
        else:
            reasons.append("校准指标与上游 RLCR-math 持平，未见严格提升。")
        return "SUPPORTED", reasons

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
            "| 模型 | 分区 | 论文 Acc (%) | 实测 Acc (%) | Δ Acc (pp) | "
            "论文 AUROC | 实测 AUROC | Δ AUROC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for model_name in ("RLCR-math", "RLVR-math"):
            reference_model = self.comparison.reference.models[model_name]
            measured = results[model_name].averages
            for partition, label in (("id", "ID average"), ("ood", "OOD average")):
                paper = reference_model.averages[partition]
                actual = measured[partition].metrics
                lines.append(
                    f"| {model_name} | {label} | "
                    f"{self._percent(paper.accuracy)} | {self._percent(actual.accuracy)} | "
                    f"{self._signed_pp(actual.accuracy, paper.accuracy)} | "
                    f"{self._metric(paper.auroc)} | {self._precise_metric(actual.auroc)} | "
                    f"{self._signed_metric(actual.auroc, paper.auroc)} |"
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

    @staticmethod
    def _percent(value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.2f}"

    @staticmethod
    def _metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    @staticmethod
    def _precise_metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    @staticmethod
    def _signed_pp(actual: float | None, expected: float | None) -> str:
        return (
            "n/a"
            if actual is None or expected is None
            else f"{100 * (actual - expected):+.2f}"
        )

    @staticmethod
    def _signed_metric(actual: float | None, expected: float | None) -> str:
        return "n/a" if actual is None or expected is None else f"{actual - expected:+.4f}"
