"""Rules for T11 spec hypothesis evidence and verdict precedence."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from cygnus.evaluation.criteria import CriterionResult, CriterionStatus


class HypothesisVerdictPolicy:
    """Decides SUPPORTED / REFUTED / INSUFFICIENT_DATA from calibration metrics."""

    METRICS = ("auroc", "brier_score", "accuracy")
    HIGHER_IS_BETTER = {
        "auroc": True,
        "brier_score": False,
        "accuracy": True,
    }
    PARTITIONS = ("id", "ood")

    def calibration_evidence(
        self,
        rubric: Mapping[str, Mapping[str, float | None]],
        upstream: Mapping[str, Mapping[str, float | None]],
    ) -> dict[str, Any]:
        """Compare rubric-rlcr against upstream RLCR-math on ID and OOD."""
        evidence: dict[str, Any] = {}
        for partition in self.PARTITIONS:
            evidence[partition] = {}
            for metric in self.METRICS:
                rubric_value = rubric.get(partition, {}).get(metric)
                upstream_value = upstream.get(partition, {}).get(metric)
                if rubric_value is None or upstream_value is None:
                    evidence[partition][metric] = {
                        "rubric_rlcr": rubric_value,
                        "upstream_rlcr": upstream_value,
                        "delta": None,
                        "beats_upstream_rlcr": None,
                        "worse_than_upstream_rlcr": None,
                    }
                    continue
                delta = rubric_value - upstream_value
                higher_is_better = self.HIGHER_IS_BETTER[metric]
                better = delta > 0 if higher_is_better else delta < 0
                worse = delta < 0 if higher_is_better else delta > 0
                evidence[partition][metric] = {
                    "rubric_rlcr": rubric_value,
                    "upstream_rlcr": upstream_value,
                    "delta": delta,
                    "beats_upstream_rlcr": better,
                    "worse_than_upstream_rlcr": worse,
                }
        return evidence

    def verdict(
        self,
        criteria: Sequence[CriterionResult],
        evaluation_complete: bool,
        evidence: Mapping[str, Any],
    ) -> tuple[str, list[str]]:
        """Apply FAIL, then INSUFFICIENT_DATA, then upstream comparison."""
        failed = [
            item.criterion_id
            for item in criteria
            if CriterionStatus(item.status) == CriterionStatus.FAIL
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
            for item in criteria
            if CriterionStatus(item.status) == CriterionStatus.INCOMPLETE
        ]
        insufficient_reasons = []
        if incomplete:
            insufficient_reasons.append(
                "T10 成立判据证据不完整：" + ", ".join(incomplete)
            )
        if not evaluation_complete:
            insufficient_reasons.append(
                "T10 report.json 的八集评测未标记为 complete"
            )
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
            "rubric-rlcr 的 ID 与 OOD 平均 AUROC 和准确率均不低于上游 RLCR-math，"
            "Brier score 均不高于上游 RLCR-math。",
        ]
        if strictly_better:
            reasons.append("严格更优项：" + ", ".join(strictly_better) + "。")
        else:
            reasons.append("校准指标与上游 RLCR-math 持平，未见严格提升。")
        return "SUPPORTED", reasons
