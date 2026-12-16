"""JSON/CLI adapter for the T6 real-material evidence gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.information_audit import SoftwareVersionReader
from cygnus.audit.model import AuditDeclarationError
from cygnus.audit.real_material import (
    FieldEvidence,
    MeasurementEvidence,
    RealMaterialAuditResult,
    RealMaterialAuditor,
    RealMaterialDeclaration,
    RealMaterialSource,
)


@dataclass(frozen=True)
class LoadedRealMaterialDeclaration:
    raw_bytes: bytes
    declaration: RealMaterialDeclaration

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw_bytes).hexdigest()

    @property
    def input_sha256(self) -> str | None:
        """No unaggregated trajectory input is loaded, so no input hash exists."""
        return None


class RealMaterialDocumentReader:
    """Detects and parses a real-material audit declaration."""

    DECLARATION_KIND = "real_material_audit"

    def matches(self, path: Path) -> bool:
        raw = path.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return False
        return (
            isinstance(payload, dict)
            and payload.get("declaration_kind") == self.DECLARATION_KIND
        )

    def read(self, path: Path) -> LoadedRealMaterialDeclaration:
        raw = path.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditDeclarationError(f"invalid JSON input: {exc}") from exc
        if not isinstance(payload, dict):
            raise AuditDeclarationError("top-level declaration must be a JSON object")
        if payload.get("schema_version") != 1:
            raise AuditDeclarationError("schema_version must be 1")
        if "p" in payload:
            raise AuditDeclarationError(
                "unqualified cross-layer 'p' is forbidden in real material declarations"
            )
        if payload.get("declaration_kind") != self.DECLARATION_KIND:
            raise AuditDeclarationError(
                "declaration_kind must be real_material_audit for this reader"
            )
        inputs = payload.get("trajectory_inputs", [])
        if not isinstance(inputs, list):
            raise AuditDeclarationError("trajectory_inputs must be a list")
        if inputs:
            raise AuditDeclarationError(
                "trajectory input ingestion is not supported by this evidence gate; "
                "declare trajectory_inputs as [] when no unaggregated input exists"
            )
        sources_raw = payload.get("sources")
        if not isinstance(sources_raw, list) or not sources_raw:
            raise AuditDeclarationError("sources must be a non-empty list")
        sources = []
        for index, item in enumerate(sources_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(f"sources[{index}] must be an object")
            artifacts = item.get("observed_artifacts", [])
            available = item.get("available_fields", [])
            if not isinstance(artifacts, list) or not all(
                isinstance(entry, str) for entry in artifacts
            ):
                raise AuditDeclarationError(
                    f"sources[{index}].observed_artifacts must be a list of strings"
                )
            if not isinstance(available, list) or not all(
                isinstance(entry, str) for entry in available
            ):
                raise AuditDeclarationError(
                    f"sources[{index}].available_fields must be a list of strings"
                )
            flags = item.get("unaggregated_training_rollout", False)
            if not isinstance(flags, bool):
                raise AuditDeclarationError(
                    f"sources[{index}].unaggregated_training_rollout must be a boolean"
                )
            try:
                sources.append(
                    RealMaterialSource(
                        source_id=str(item["source_id"]),
                        kind=str(item["kind"]),
                        locator=str(item["locator"]),
                        revision=(
                            str(item["revision"])
                            if item.get("revision") is not None
                            else None
                        ),
                        observed_artifacts=tuple(artifacts),
                        available_fields=tuple(available),
                        unaggregated_training_rollout=flags,
                        why_not_rollout=str(item.get("why_not_rollout", "")),
                    )
                )
            except KeyError as exc:
                raise AuditDeclarationError(
                    f"sources[{index}] missing required field {exc}"
                ) from exc
        declaration = RealMaterialDeclaration(
            study_id=str(payload.get("study_id", "")),
            sources=tuple(sources),
            trajectory_inputs=tuple(str(entry) for entry in inputs),
        )
        return LoadedRealMaterialDeclaration(raw, declaration)


class RealMaterialReportSerializer:
    """Builds the machine-readable evidence-gate report and human summary."""

    def __init__(self, root: Path) -> None:
        self.version_reader = SoftwareVersionReader()
        self.root = root

    @staticmethod
    def _measurement(measurement: MeasurementEvidence) -> dict[str, Any]:
        return {
            "status": measurement.status,
            "value": measurement.value,
            "reason": measurement.reason,
            "missing_fields": list(measurement.missing_fields),
        }

    @staticmethod
    def _field(field: FieldEvidence) -> dict[str, Any]:
        return {
            "label_zh": field.label_zh,
            "present_in_unaggregated_trajectory": field.present_in_unaggregated_trajectory,
            "present_in_any_source": bool(field.providing_sources),
            "providing_sources": list(field.providing_sources),
            "capability_downgrade": field.capability_downgrade,
        }

    def build_report(
        self,
        loaded: LoadedRealMaterialDeclaration,
        result: RealMaterialAuditResult,
    ) -> dict[str, Any]:
        declaration = loaded.declaration
        input_sha256 = loaded.input_sha256
        return {
            "status": result.status,
            "schema_version": 1,
            "study_id": declaration.study_id,
            "input_sha256": input_sha256,
            "input_hash": {
                "status": "no_input_exists" if input_sha256 is None else "verified",
                "value": input_sha256,
                "note": (
                    "未发现未聚合真实训练轨迹输入，因此不存在输入哈希；"
                    "input_sha256=null，不推断或生成输入哈希。"
                    if input_sha256 is None
                    else "已记录声明的轨迹输入哈希。"
                ),
            },
            "declaration_sha256": loaded.sha256,
            "software": self.version_reader.read(self.root).as_dict(),
            "semantics": {
                "audit_kind": "real_material_trajectory_audit",
                "required_rollout_semantics": (
                    "未聚合训练 rollout 轨迹，逐条包含 question/group/solve_segment/"
                    "confidence/outcome/reward_components/token/logprob/mask"
                ),
                "substitute_values_generated": False,
            },
            "trajectory_inputs": list(declaration.trajectory_inputs),
            "sources": [
                {
                    "source_id": source.source_id,
                    "kind": source.kind,
                    "locator": source.locator,
                    "revision": source.revision,
                    "observed_artifacts": list(source.observed_artifacts),
                    "available_fields": list(source.available_fields),
                    "missing_required_fields": list(source.missing_required_fields),
                    "unaggregated_training_rollout": source.unaggregated_training_rollout,
                    "why_not_rollout": source.why_not_rollout,
                }
                for source in declaration.sources
            ],
            "required_trajectory_fields": list(result.required_fields),
            "missing_fields": list(result.missing_fields),
            "field_evidence": {
                field.field_id: self._field(field) for field in result.field_evidence
            },
            "counterexample_frequency": self._measurement(result.counterexample_frequency),
            "frozen_actor_gradient_recomputation": self._measurement(
                result.frozen_actor_gradient
            ),
            "no_substitute_values": result.no_substitute_values,
            "limitations": [
                "这是真实材料证据门审计：未发现未聚合真实训练轨迹输入时，"
                "必须输出 insufficient_evidence，且不生成合成或替代数值。",
                "缺少真实轨迹不推翻有限见证上的数学反例；但它把论文实验现象解释、"
                "反例机制发生频率与冻结 actor 梯度复算降级为未实测。",
                "本命令不修改生产 RewardEntry、默认配置或训练路径。",
            ],
        }

    def render_human(self, report: dict[str, Any]) -> str:
        lines = [
            f"真实材料审计 [{report['study_id']}]: {report['status']}",
            "无未聚合真实轨迹输入：trajectory_inputs=[]" if not report["trajectory_inputs"]
            else f"轨迹输入: {report['trajectory_inputs']}",
            "输入哈希: 不存在（input_sha256=null，不生成或推断输入哈希）"
            if report["input_sha256"] is None
            else f"输入哈希: {report['input_sha256']}",
            "缺失字段 (" + str(len(report["missing_fields"])) + "): "
            + ", ".join(report["missing_fields"]),
        ]
        for field_id in report["required_trajectory_fields"]:
            entry = report["field_evidence"][field_id]
            providers = (
                ", ".join(entry["providing_sources"]) if entry["providing_sources"] else "无"
            )
            lines.append(
                f"  {field_id} ({entry['label_zh']}): "
                f"未聚合轨迹中存在={entry['present_in_unaggregated_trajectory']}；"
                f"部分提供来源={providers}；降级={entry['capability_downgrade']}"
            )
        for key, label in (
            ("counterexample_frequency", "反例机制发生频率"),
            ("frozen_actor_gradient_recomputation", "冻结 actor 梯度复算"),
        ):
            item = report[key]
            lines.append(
                f"{label}: {item['status']} (value={item['value']}) — {item['reason']}"
            )
        lines.append("来源:")
        for source in report["sources"]:
            revision = source["revision"] or "无固定 revision"
            lines.append(
                f"  {source['source_id']}: {source['kind']} {source['locator']} "
                f"[{revision}] 未聚合训练rollout={source['unaggregated_training_rollout']} — "
                f"{source['why_not_rollout']}"
            )
        lines.append(
            f"无替代数值: {report['no_substitute_values']}（未生成任何合成或替代数值）"
        )
        lines.append(f"声明文件 SHA-256: {report['declaration_sha256']}")
        lines.append(
            "输入 SHA-256: 不存在（input_sha256=null）"
            if report["input_sha256"] is None
            else f"输入 SHA-256: {report['input_sha256']}"
        )
        return "\n".join(lines)
