"""JSON/CLI adapter for the T6 real-material evidence gate and measurement path."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.information_audit import SoftwareVersionReader
from cygnus.audit.exact import exact_rational
from cygnus.audit.model import AuditDeclarationError
from cygnus.audit.real_material import (
    FieldEvidence,
    MeasurementEvidence,
    MechanismGroupObservation,
    RealMaterialAuditResult,
    RealMaterialAuditor,
    RealMaterialDeclaration,
    RealMaterialSource,
    TrajectoryInputClass,
    TrajectoryInputFile,
    TrajectoryMaterial,
    TrajectoryRecord,
)


@dataclass(frozen=True)
class LoadedRealMaterialDeclaration:
    raw_bytes: bytes
    declaration: RealMaterialDeclaration
    trajectory_material: TrajectoryMaterial | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw_bytes).hexdigest()

    @property
    def input_sha256(self) -> str | None:
        if self.trajectory_material is None:
            return None
        if len(self.trajectory_material.files) == 1:
            return self.trajectory_material.files[0].sha256
        payload = "\n".join(
            f"{item.name}:{item.sha256}" for item in self.trajectory_material.files
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def input_classification(self) -> TrajectoryInputClass:
        if self.trajectory_material is not None:
            return self.trajectory_material.input_class
        return self.declaration.trajectory_input_class


class TrajectoryInputReader:
    """Parses explicitly supplied rollout files with exact rational fields."""

    RECORD_FIELDS = (
        "question",
        "group",
        "solve_segment",
        "confidence",
        "outcome",
        "reward_components",
        "token",
        "logprob",
        "mask",
    )

    def read(
        self, declaration_path: Path, input_names: tuple[str, ...]
    ) -> tuple[TrajectoryMaterial | None, tuple[dict[str, str], ...]]:
        if not input_names:
            return None, ()
        payload = self._declaration_payload(declaration_path)
        kind_raw = payload.get("trajectory_input_kind", "unspecified")
        try:
            input_class = TrajectoryInputClass(kind_raw)
        except ValueError as exc:
            raise AuditDeclarationError(
                "trajectory_input_kind must be one of witness, official, unspecified"
            ) from exc
        files = []
        file_metadata = []
        for name in input_names:
            path = declaration_path.parent / name
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            records = self._records(self._input_payload(raw, name), name)
            files.append(TrajectoryInputFile(name=name, sha256=digest, records=records))
            file_metadata.append(
                {"input": name, "sha256": digest, "record_count": str(len(records))}
            )
        material = TrajectoryMaterial(
            input_class=input_class, files=tuple(files)
        )
        return material, tuple(file_metadata)

    @staticmethod
    def _declaration_payload(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_bytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditDeclarationError(f"invalid JSON input: {exc}") from exc
        if not isinstance(payload, dict):
            raise AuditDeclarationError("top-level declaration must be a JSON object")
        return payload

    @staticmethod
    def _input_payload(raw: bytes, name: str) -> list[Any]:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditDeclarationError(
                f"invalid JSON trajectory input {name!r}: {exc}"
            ) from exc
        if isinstance(payload, dict):
            payload = payload.get("records")
        if not isinstance(payload, list) or not payload:
            raise AuditDeclarationError(
                f"trajectory input {name!r} must be a non-empty record list or "
                "an object with a non-empty records list"
            )
        return payload

    def _records(self, rows: list[Any], name: str) -> tuple[TrajectoryRecord, ...]:
        records = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise AuditDeclarationError(
                    f"trajectory input {name!r} record {index} must be an object"
                )
            unknown = sorted(set(row) - set(self.RECORD_FIELDS))
            if unknown:
                raise AuditDeclarationError(
                    f"trajectory input {name!r} record {index} has unknown fields: {unknown}"
                )
            records.append(self._record(row, f"{name}[{index}]"))
        return tuple(records)

    def _record(self, row: dict[str, Any], label: str) -> TrajectoryRecord:
        try:
            question = self._optional_string(row, "question", label)
            group = self._optional_string(row, "group", label)
            solve_segment = self._optional_string(row, "solve_segment", label)
            confidence = self._optional_rational(row, "confidence", label)
            outcome = self._optional_rational(row, "outcome", label)
            reward_components = self._optional_reward_components(row, label)
            token = self._optional_tokens(row, label)
            logprob = self._optional_logprobs(row, label)
            mask = self._optional_mask(row, label)
        except (TypeError, ValueError) as exc:
            raise AuditDeclarationError(str(exc)) from exc
        return TrajectoryRecord(
            question=question,
            group=group,
            solve_segment=solve_segment,
            confidence=confidence,
            outcome=outcome,
            reward_components=reward_components,
            token=token,
            logprob=logprob,
            mask=mask,
        )

    @staticmethod
    def _optional_string(
        row: dict[str, Any], field: str, label: str
    ) -> str | None:
        if field not in row:
            return None
        value = row[field]
        if not isinstance(value, str) or not value:
            raise AuditDeclarationError(f"{label}.{field} must be a non-empty string")
        return value

    @staticmethod
    def _optional_rational(
        row: dict[str, Any], field: str, label: str
    ) -> Any:
        if field not in row:
            return None
        value = row[field]
        if isinstance(value, bool) or isinstance(value, float):
            raise AuditDeclarationError(
                f"{label}.{field} must be an exact rational string or integer, not a float"
            )
        return exact_rational.parse(value, f"{label}.{field}")

    @staticmethod
    def _optional_reward_components(
        row: dict[str, Any], label: str
    ) -> tuple[tuple[str, Any], ...] | None:
        if "reward_components" not in row:
            return None
        value = row["reward_components"]
        if not isinstance(value, dict) or not value:
            raise AuditDeclarationError(
                f"{label}.reward_components must be a non-empty object"
            )
        components = []
        for name, component in value.items():
            if not isinstance(name, str) or not name:
                raise AuditDeclarationError(
                    f"{label}.reward_components keys must be non-empty strings"
                )
            if isinstance(component, bool) or isinstance(component, float):
                raise AuditDeclarationError(
                    f"{label}.reward_components.{name} must be an exact rational, not a float"
                )
            components.append(
                (name, exact_rational.parse(component, f"{label}.reward_components.{name}"))
            )
        return tuple(sorted(components))

    @staticmethod
    def _optional_tokens(
        row: dict[str, Any], label: str
    ) -> tuple[str, ...] | None:
        if "token" not in row:
            return None
        value = row["token"]
        if not isinstance(value, list) or not value:
            raise AuditDeclarationError(
                f"{label}.token must be a non-empty list of token strings or integers"
            )
        tokens = []
        for index, item in enumerate(value):
            if isinstance(item, bool) or isinstance(item, float):
                raise AuditDeclarationError(
                    f"{label}.token[{index}] must be a string or integer"
                )
            if isinstance(item, str):
                if not item:
                    raise AuditDeclarationError(f"{label}.token[{index}] must be non-empty")
                tokens.append(item)
            elif isinstance(item, int):
                tokens.append(str(item))
            else:
                raise AuditDeclarationError(
                    f"{label}.token[{index}] must be a string or integer"
                )
        return tuple(tokens)

    @staticmethod
    def _optional_logprobs(
        row: dict[str, Any], label: str
    ) -> tuple[Any, ...] | None:
        if "logprob" not in row:
            return None
        value = row["logprob"]
        if not isinstance(value, list):
            raise AuditDeclarationError(
                f"{label}.logprob must be a list of exact rational values"
            )
        values = []
        for index, item in enumerate(value):
            if isinstance(item, bool) or isinstance(item, float):
                raise AuditDeclarationError(
                    f"{label}.logprob[{index}] must be an exact rational, not a float"
                )
            values.append(exact_rational.parse(item, f"{label}.logprob[{index}]"))
        return tuple(values)

    @staticmethod
    def _optional_mask(row: dict[str, Any], label: str) -> tuple[int, ...] | None:
        if "mask" not in row:
            return None
        value = row["mask"]
        if not isinstance(value, list):
            raise AuditDeclarationError(f"{label}.mask must be a list of 0/1 integers")
        mask = []
        for index, item in enumerate(value):
            if isinstance(item, bool):
                raise AuditDeclarationError(f"{label}.mask[{index}] must be 0 or 1")
            if isinstance(item, str) and item in ("0", "1"):
                mask.append(int(item))
            elif isinstance(item, int) and item in (0, 1):
                mask.append(item)
            else:
                raise AuditDeclarationError(
                    f"{label}.mask[{index}] must be 0 or 1, not {item!r}"
                )
        return tuple(mask)


class RealMaterialDocumentReader:
    """Detects and parses a real-material audit declaration."""

    DECLARATION_KIND = "real_material_audit"

    def __init__(self) -> None:
        self.input_reader = TrajectoryInputReader()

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
        if not isinstance(inputs, list) or not all(
            isinstance(entry, str) and entry for entry in inputs
        ):
            raise AuditDeclarationError(
                "trajectory_inputs must be a list of non-empty input path strings"
            )
        kind_raw = payload.get("trajectory_input_kind", "unspecified")
        try:
            input_class = TrajectoryInputClass(kind_raw)
        except ValueError as exc:
            raise AuditDeclarationError(
                "trajectory_input_kind must be one of witness, official, unspecified"
            ) from exc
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
            trajectory_inputs=tuple(inputs),
            trajectory_input_class=input_class,
        )
        material, _ = self.input_reader.read(path, declaration.trajectory_inputs)
        return LoadedRealMaterialDeclaration(raw, declaration, material)


class RealMaterialReportSerializer:
    """Builds the machine-readable evidence-gate report and human summary."""

    def __init__(self, root: Path) -> None:
        self.version_reader = SoftwareVersionReader()
        self.root = root

    @staticmethod
    def _measurement(measurement: MeasurementEvidence) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": measurement.status,
            "value": measurement.value,
            "reason": measurement.reason,
            "missing_fields": list(measurement.missing_fields),
            "definition": measurement.definition,
            "summary": dict(measurement.summary),
            "per_group": [
                {
                    "group_id": row.group_id,
                    "question": row.question,
                    "segment_count": row.segment_count,
                    "reward_optimal_segment": row.reward_optimal_segment,
                    "accuracy_optimal_segment": row.accuracy_optimal_segment,
                    "reward_optimal_accuracy": row.reward_optimal_accuracy,
                    "accuracy_optimal_accuracy": row.accuracy_optimal_accuracy,
                    "strict_accuracy_inversion": row.strict_accuracy_inversion,
                    "mean_confidence_by_segment": dict(row.mean_confidence_by_segment),
                }
                for row in measurement.per_group
            ],
            "token_contributions": dict(measurement.token_contributions),
        }
        if measurement.status != "measured":
            payload["per_group"] = payload["per_group"]
            payload["token_contributions"] = {}
        return payload

    @staticmethod
    def _field(field: FieldEvidence) -> dict[str, Any]:
        return {
            "label_zh": field.label_zh,
            "present_in_unaggregated_trajectory": field.present_in_unaggregated_trajectory,
            "present_in_any_source": bool(field.providing_sources),
            "present_record_count": field.present_record_count,
            "record_count": field.record_count,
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
        material = loaded.trajectory_material
        input_class = loaded.input_classification.value
        official_present = bool(
            material is not None
            and material.input_class is TrajectoryInputClass.OFFICIAL
        )
        if material is None:
            classification_note = (
                "未提供轨迹输入；官方真实未聚合训练轨迹缺失，不能生成替代数值。"
            )
        elif material.input_class is TrajectoryInputClass.WITNESS:
            classification_note = (
                "这是仓库内小型有限见证输入（witness），只用于验证字段校验与精确复算路径，"
                "不是论文官方真实 rollout，也不能作为论文实验现象实证反证。"
            )
        elif material.input_class is TrajectoryInputClass.OFFICIAL:
            classification_note = (
                "声明为 official 真实输入；审计仅按输入文件哈希与字段声明复算，"
                "不额外验证其来源真实性。"
            )
        else:
            classification_note = (
                "轨迹输入未声明为 official；不得当作论文官方真实 rollout 证据。"
            )
        report = {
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
                    else "已记录声明的轨迹输入文件内容 SHA-256。"
                ),
            },
            "trajectory_input_kind": input_class,
            "trajectory_input_classification": {
                "kind": input_class,
                "is_official_real_data": official_present,
                "note": classification_note,
            },
            "official_real_data_supplied": official_present,
            "record_count": result.record_count,
            "declaration_sha256": loaded.sha256,
            "software": self.version_reader.read(self.root).as_dict(),
            "semantics": {
                "audit_kind": "real_material_trajectory_audit",
                "required_rollout_semantics": (
                    "未聚合训练 rollout 轨迹，逐条包含 question/group/solve_segment/"
                    "confidence/outcome/reward_components/token/logprob/mask"
                ),
                "substitute_values_generated": False,
                "trajectory_input_role": classification_note,
                "official_paper_rollouts_claimed": official_present,
            },
            "trajectory_inputs": list(declaration.trajectory_inputs),
            "trajectory_input_files": (
                []
                if material is None
                else [
                    {
                        "input": item.name,
                        "sha256": item.sha256,
                        "record_count": len(item.records),
                    }
                    for item in material.files
                ]
            ),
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
                "这是真实材料审计：未提供未聚合真实训练轨迹输入或字段缺失时，"
                "相应测量输出 insufficient_evidence，且不生成合成或替代数值。",
                "缺少真实轨迹不推翻有限见证上的数学反例；但它把论文实验现象解释、"
                "反例机制发生频率与冻结 actor 梯度复算降级为未实测。",
                "仓库内 witness 轨迹仅用于验证完整路径与降级路径，不是论文真实 rollout。",
                "本命令不修改生产 RewardEntry、默认配置或训练路径。",
            ],
        }
        return report

    def render_human(self, report: dict[str, Any]) -> str:
        classification = report["trajectory_input_classification"]
        if not report["trajectory_inputs"]:
            input_line = "无未聚合真实轨迹输入：trajectory_inputs=[]"
        else:
            input_line = (
                f"轨迹输入: {report['trajectory_inputs']} "
                f"(类别={classification['kind']}, "
                f"official_real_data={classification['is_official_real_data']})"
            )
        lines = [
            f"真实材料审计 [{report['study_id']}]: {report['status']}",
            input_line,
            classification["note"],
            "输入哈希: 不存在（input_sha256=null，不生成或推断输入哈希）"
            if report["input_sha256"] is None
            else f"输入哈希: {report['input_sha256']}",
            "缺失字段 (" + str(len(report["missing_fields"])) + "): "
            + ", ".join(report["missing_fields"]),
        ]
        if report["record_count"]:
            lines.append(f"已加载轨迹记录数: {report['record_count']}")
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
            if item.get("definition"):
                lines.append(f"  定义: {item['definition']}")
            if item.get("token_contributions"):
                lines.append(
                    "  按 token 贡献: "
                    + ", ".join(
                        f"{token}={value}"
                        for token, value in item["token_contributions"].items()
                    )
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
