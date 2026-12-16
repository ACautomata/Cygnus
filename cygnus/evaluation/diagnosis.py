"""Rule-based diagnosis for observed paper-evaluation differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Math500Diagnostics:
    """Validated T8 MATH-500 audit artifacts and their source digests."""

    rejudge: tuple[Mapping[str, object], ...]
    degeneracy: tuple[Mapping[str, object], ...]
    sources: tuple[Mapping[str, str], ...]


class DifferenceDiagnosisPolicy:
    """Builds a machine-auditable troubleshooting conclusion without hardcoding."""

    ACCURACY_THRESHOLD_PP = 5.0
    AUROC_THRESHOLD = 0.05

    def pipeline_violations(
        self,
        measured: Mapping[str, Mapping[str, Mapping[str, float | None]]],
        paper: Mapping[str, Mapping[str, Mapping[str, float | None]]],
    ) -> list[dict[str, Any]]:
        violations: list[dict[str, Any]] = []
        for model_name in sorted(measured):
            for partition in ("id", "ood"):
                actual = measured[model_name].get(partition, {})
                expected = paper.get(model_name, {}).get(partition, {})
                actual_accuracy = actual.get("accuracy")
                paper_accuracy = expected.get("accuracy")
                if actual_accuracy is not None and paper_accuracy is not None:
                    delta_pp = 100.0 * (actual_accuracy - paper_accuracy)
                    if abs(delta_pp) > self.ACCURACY_THRESHOLD_PP:
                        violations.append(
                            {
                                "model": model_name,
                                "partition": partition,
                                "metric": "accuracy",
                                "paper_value": paper_accuracy,
                                "measured_value": actual_accuracy,
                                "delta_pp": delta_pp,
                                "threshold_pp": self.ACCURACY_THRESHOLD_PP,
                            }
                        )
                actual_auroc = actual.get("auroc")
                paper_auroc = expected.get("auroc")
                if actual_auroc is not None and paper_auroc is not None:
                    delta = actual_auroc - paper_auroc
                    if abs(delta) > self.AUROC_THRESHOLD:
                        violations.append(
                            {
                                "model": model_name,
                                "partition": partition,
                                "metric": "auroc",
                                "paper_value": paper_auroc,
                                "measured_value": actual_auroc,
                                "delta": delta,
                                "threshold": self.AUROC_THRESHOLD,
                            }
                        )
        return violations

    def build(
        self,
        measured: Mapping[str, Mapping[str, Mapping[str, float | None]]],
        paper: Mapping[str, Mapping[str, Mapping[str, float | None]]],
        math500_accuracy: Mapping[str, float | None],
        diagnostics: Math500Diagnostics | None,
    ) -> dict[str, Any]:
        violations = self.pipeline_violations(measured, paper)
        if diagnostics is None:
            status = "rule_based_only" if violations else "not_triggered"
            limitations = [
                "未提供 T8 MATH-500 审计产物；仅依据管线差异阈值作规则结论。",
                "缺少上游保存输出判分复算与重复生成退化统计，无法量化各自影响。",
            ]
            return {
                "status": status,
                "pipeline_violations": violations,
                "rejudge": [],
                "degeneracy": [],
                "sources": [],
                "limitations": limitations,
                "conclusions": self.conclusions(violations, [], [], None),
                "attribution_boundary": self.attribution_boundary(),
            }
        rejudge = [
            self.rejudge_record(record) for record in diagnostics.rejudge
        ]
        degeneracy, rlcr_stored = self.degeneracy_records(
            diagnostics.degeneracy,
            diagnostics.rejudge,
            math500_accuracy.get("RLCR-math"),
        )
        return {
            "status": (
                "audit_artifacts_reviewed"
                if violations
                else "not_triggered"
            ),
            "pipeline_violations": violations,
            "rejudge": rejudge,
            "degeneracy": degeneracy,
            "sources": [dict(source) for source in diagnostics.sources],
            "limitations": [],
            "conclusions": self.conclusions(
                violations, rejudge, degeneracy, rlcr_stored
            ),
            "attribution_boundary": self.attribution_boundary(),
        }

    def rejudge_record(
        self, record: Mapping[str, object]
    ) -> dict[str, Any]:
        return {
            "model": str(record["model"]),
            "n": int(record["n"]),
            "stored_accuracy": float(record["stored_accuracy"]),
            "recomputed_accuracy": float(record["recomputed_accuracy"]),
            "label_differences": int(record["label_differences"]),
            "verification_errors": int(record["verification_errors"]),
        }

    def degeneracy_records(
        self,
        degeneracy: Sequence[Mapping[str, object]],
        rejudge: Sequence[Mapping[str, object]],
        rlcr_math500_accuracy: float | None,
    ) -> tuple[list[dict[str, Any]], float | None]:
        rlcr_stored = None
        for record in rejudge:
            if str(record.get("model")) == "RLCR":
                rlcr_stored = float(record["stored_accuracy"])
        records: list[dict[str, Any]] = []
        for record in degeneracy:
            model = str(record["model"])
            n = int(record["n"])
            ge_20 = int(record["consecutive_word_run_ge_20"])
            gap_share = None
            classification = "not_quantified"
            if (
                model == "cygnus-RLCR"
                and rlcr_stored is not None
                and rlcr_math500_accuracy is not None
            ):
                gap_count = n * (rlcr_stored - rlcr_math500_accuracy)
                if gap_count > 0:
                    gap_share = ge_20 / gap_count
                    classification = (
                        "minority" if gap_share < 0.5 else "substantial"
                    )
            records.append(
                {
                    "model": model,
                    "n": n,
                    "consecutive_word_run_ge_8": int(
                        record["consecutive_word_run_ge_8"]
                    ),
                    "consecutive_word_run_ge_20": ge_20,
                    "max_consecutive_word_run": int(
                        record["max_consecutive_word_run"]
                    ),
                    "gap_share": gap_share,
                    "share_classification": classification,
                }
            )
        return records, rlcr_stored

    def conclusions(
        self,
        violations: Sequence[Mapping[str, Any]],
        rejudge: Sequence[Mapping[str, Any]],
        degeneracy: Sequence[Mapping[str, Any]],
        rlcr_stored: float | None,
    ) -> list[dict[str, Any]]:
        conclusions: list[dict[str, Any]] = []
        if rejudge:
            differences = sum(
                int(record["label_differences"]) for record in rejudge
            )
            basis = [
                f"{record['model']}: stored={record['stored_accuracy']:.4f}, "
                f"recomputed={record['recomputed_accuracy']:.4f}, "
                f"label_differences={record['label_differences']}, "
                f"verification_errors={record['verification_errors']}"
                for record in rejudge
            ]
            if differences == 0 and all(
                abs(
                    float(record["stored_accuracy"])
                    - float(record["recomputed_accuracy"])
                )
                <= 1e-12
                and int(record["verification_errors"]) == 0
                for record in rejudge
            ):
                finding = (
                    "Cygnus 数学判分器在上游保存输出上复算未发现标签差异，"
                    "判分路径不能解释已记录的上游与 Cygnus 差距。"
                )
            else:
                finding = (
                    f"Cygnus 数学判分器复算发现 {differences} 个标签差异；"
                    "仍需逐题审计其能否解释差距。"
                )
        else:
            basis = ["未提供上游保存输出复算审计产物。"]
            finding = "缺少数学判分复算审计，无法判断判分路径是否解释差异。"
        conclusions.append(
            {
                "id": "math_verifier",
                "finding": finding,
                "basis": basis,
            }
        )

        if degeneracy:
            cygnus = next(
                (
                    record
                    for record in degeneracy
                    if record["model"] == "cygnus-RLCR"
                ),
                None,
            )
            upstream = next(
                (
                    record
                    for record in degeneracy
                    if record["model"] == "upstream-RLCR"
                ),
                None,
            )
            basis = []
            if upstream is not None and cygnus is not None:
                basis.append(
                    f"upstream-RLCR: ge_8={upstream['consecutive_word_run_ge_8']}, "
                    f"ge_20={upstream['consecutive_word_run_ge_20']}, "
                    f"max_run={upstream['max_consecutive_word_run']}"
                )
            if cygnus is not None:
                basis.append(
                    f"cygnus-RLCR: ge_8={cygnus['consecutive_word_run_ge_8']}, "
                    f"ge_20={cygnus['consecutive_word_run_ge_20']}, "
                    f"max_run={cygnus['max_consecutive_word_run']}"
                )
                if cygnus["gap_share"] is not None:
                    basis.append(
                        f"ge_20 占 MATH-500 准确率差距 {cygnus['gap_share']:.1%}，"
                        f"分类={cygnus['share_classification']}"
                    )
            if cygnus is not None and cygnus["share_classification"] == "minority":
                finding = (
                    "Cygnus RLCR 输出存在更多重复生成退化，但按准确率差距计算"
                    "仅覆盖少数差异，不足以单独解释全部差距。"
                )
            elif (
                cygnus is not None
                and cygnus["share_classification"] == "substantial"
            ):
                finding = (
                    "重复生成退化在 Cygnus RLCR 输出中占准确率差距的显著比例，"
                    "可作为主要排查方向之一，但仍需逐题验证。"
                )
            else:
                finding = (
                    "已提供重复生成退化统计，但无法按当前准确率数据量化其占比，"
                    "需结合逐题结果继续排查。"
                )
        else:
            basis = ["未提供重复生成退化审计产物。"]
            finding = "缺少重复生成退化统计，无法量化其影响。"
        conclusions.append(
            {
                "id": "repetition_degeneracy",
                "finding": finding,
                "basis": basis,
            }
        )

        basis = []
        if rlcr_stored is not None:
            basis.append(
                f"RLCR 上游保存准确率 {rlcr_stored:.4f}；"
                "上游保存输出与 Cygnus 输出的生成路径不同。"
            )
        if violations:
            basis.append(
                f"触发 {len(violations)} 项管线差异阈值检查。"
            )
        conclusions.append(
            {
                "id": "generation_path_boundary",
                "finding": (
                    "现有证据把排查重点指向生成路径，但尚未唯一归因，"
                    "也没有完整复现论文数字；不同推理后端、执行配置与 "
                    "greedy 数值路径均可能影响输出。"
                ),
                "basis": basis,
            }
        )
        return conclusions

    def attribution_boundary(self) -> list[str]:
        return [
            "差异尚未唯一归因，不能把观察到的差距全部归于单一因素。",
            "本诊断不是同栈复现，也没有完整复现论文数字；不得声称已完成完整归因或同栈复现。",
            "重复生成退化统计是诊断量，不是正确性规则。",
        ]
