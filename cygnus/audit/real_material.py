"""Evidence gate for real, unaggregated training rollouts (spec #125 / T6).

The audit command refuses to substitute synthetic finite witnesses or
generated numbers for real rollout evidence.  This module owns the canonical
list of required trajectory fields, the per-field capability downgrade when a
field is absent, and the status rule that produces ``insufficient_evidence``.
"""

from __future__ import annotations

from dataclasses import dataclass

from cygnus.audit.model import AuditDeclarationError


@dataclass(frozen=True)
class TrajectoryFieldRequirement:
    """One field required from an unaggregated training rollout record."""

    field_id: str
    label_zh: str
    capability_downgrade: str


REQUIRED_TRAJECTORY_FIELDS: tuple[TrajectoryFieldRequirement, ...] = (
    TrajectoryFieldRequirement(
        field_id="question",
        label_zh="题目",
        capability_downgrade=(
            "无法按题目组织与配对样本，无法定义同题组或题级聚类区间；"
            "反例机制发生频率失去题目维度。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="group",
        label_zh="同题组",
        capability_downgrade=(
            "无法确认同一题目的 K 条 rollout 分组，无法复算组内中心化 advantage "
            "或冻结 actor 的组归一化梯度。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="solve_segment",
        label_zh="解题段",
        capability_downgrade=(
            "无法定位信息状态 F 的解题段，无法重打分、复算条件正确率或条件 Brier 风险。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="confidence",
        label_zh="置信度",
        capability_downgrade=(
            "无法计算论文 Eq.8/代码奖励的 Brier 项，无法测量条件校准、置信度分布 "
            "或反例机制的触发频率。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="outcome",
        label_zh="正确性结果",
        capability_downgrade=(
            "无法判定每条 rollout 的正确性，无法测量准确率、反例机制发生频率 "
            "或奖励的正确性分量。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="reward_components",
        label_zh="奖励分量",
        capability_downgrade=(
            "无法核对格式/准确率/Brier 分量与总奖励的关系，也无法核对奖励形状候选。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="token",
        label_zh="token 序列",
        capability_downgrade=(
            "无法按 token 对齐生成文本、掩码与 log-prob，无法复算策略梯度。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="logprob",
        label_zh="逐 token log-prob",
        capability_downgrade=(
            "无法复算冻结 actor 的行为策略 score function、per-token log-prob 或 ratio；"
            "冻结 actor 梯度复算降级为 insufficient_evidence。"
        ),
    ),
    TrajectoryFieldRequirement(
        field_id="mask",
        label_zh="loss mask",
        capability_downgrade=(
            "无法区分参与 loss 的 completion token 与 EOS 之后或截断填充的 token，"
            "无法复算真实梯度权重。"
        ),
    ),
)

_REQUIRED_BY_ID = {item.field_id: item for item in REQUIRED_TRAJECTORY_FIELDS}


def required_field_ids() -> tuple[str, ...]:
    return tuple(item.field_id for item in REQUIRED_TRAJECTORY_FIELDS)


@dataclass(frozen=True)
class RealMaterialSource:
    """One inspected material source and the required fields it can provide."""

    source_id: str
    kind: str
    locator: str
    revision: str | None
    observed_artifacts: tuple[str, ...]
    available_fields: tuple[str, ...]
    unaggregated_training_rollout: bool
    why_not_rollout: str

    def __post_init__(self) -> None:
        if not self.source_id:
            raise AuditDeclarationError("source_id must be non-empty")
        unknown = [field for field in self.available_fields if field not in _REQUIRED_BY_ID]
        if unknown:
            raise AuditDeclarationError(
                f"source {self.source_id!r} declares unknown trajectory fields: {unknown}"
            )
        if self.unaggregated_training_rollout and not self.why_not_rollout:
            raise AuditDeclarationError(
                f"source {self.source_id!r} must explain its rollout evidence status"
            )
        if not self.unaggregated_training_rollout and not self.why_not_rollout:
            raise AuditDeclarationError(
                f"source {self.source_id!r} must explain why it is not an unaggregated "
                "training rollout"
            )

    @property
    def missing_required_fields(self) -> tuple[str, ...]:
        return tuple(
            field_id
            for field_id in required_field_ids()
            if field_id not in self.available_fields
        )


@dataclass(frozen=True)
class RealMaterialDeclaration:
    """Researcher's declaration of audited material sources and trajectory inputs."""

    study_id: str
    sources: tuple[RealMaterialSource, ...]
    trajectory_inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.study_id:
            raise AuditDeclarationError("study_id must be non-empty")
        if not self.sources:
            raise AuditDeclarationError("real material audit requires at least one source")
        identifiers = [source.source_id for source in self.sources]
        if len(set(identifiers)) != len(identifiers):
            raise AuditDeclarationError("source_id values must be unique")


@dataclass(frozen=True)
class FieldEvidence:
    field_id: str
    label_zh: str
    present_in_unaggregated_trajectory: bool
    providing_sources: tuple[str, ...]
    capability_downgrade: str


@dataclass(frozen=True)
class MeasurementEvidence:
    status: str
    value: str | None
    reason: str
    missing_fields: tuple[str, ...]


@dataclass(frozen=True)
class RealMaterialAuditResult:
    status: str
    required_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    field_evidence: tuple[FieldEvidence, ...]
    counterexample_frequency: MeasurementEvidence
    frozen_actor_gradient: MeasurementEvidence
    no_substitute_values: bool = True


class RealMaterialAuditor:
    """Evaluates whether real trajectory evidence can support requested measurements."""

    def audit(
        self,
        declaration: RealMaterialDeclaration,
        trajectory_input_sha256: tuple[str, ...] = (),
    ) -> RealMaterialAuditResult:
        if declaration.trajectory_inputs and not trajectory_input_sha256:
            raise AuditDeclarationError(
                "trajectory inputs were declared without verified input hashes"
            )
        if trajectory_input_sha256 and len(trajectory_input_sha256) != len(
            declaration.trajectory_inputs
        ):
            raise AuditDeclarationError(
                "every declared trajectory input must carry exactly one verified hash"
            )
        trajectory_sources = tuple(
            source for source in declaration.sources if source.unaggregated_training_rollout
        )
        if trajectory_sources and not trajectory_input_sha256:
            raise AuditDeclarationError(
                "a source claiming unaggregated training rollouts requires a verified "
                "trajectory input hash"
            )

        available_in_trajectory: set[str] = set()
        for source in trajectory_sources:
            available_in_trajectory.update(source.available_fields)

        required = required_field_ids()
        missing = tuple(field for field in required if field not in available_in_trajectory)

        field_evidence = []
        for requirement in REQUIRED_TRAJECTORY_FIELDS:
            providers = tuple(
                source.source_id
                for source in declaration.sources
                if requirement.field_id in source.available_fields
            )
            field_evidence.append(
                FieldEvidence(
                    field_id=requirement.field_id,
                    label_zh=requirement.label_zh,
                    present_in_unaggregated_trajectory=(
                        requirement.field_id in available_in_trajectory
                    ),
                    providing_sources=providers,
                    capability_downgrade=requirement.capability_downgrade,
                )
            )

        if missing:
            status = "insufficient_evidence"
            reason = (
                "缺少未聚合真实训练轨迹输入或所需字段；不生成合成模型或替代数值。"
                f"缺失字段: {', '.join(missing)}。"
            )
            frequency = MeasurementEvidence(
                status="insufficient_evidence",
                value=None,
                reason=reason,
                missing_fields=missing,
            )
            gradient = MeasurementEvidence(
                status="insufficient_evidence",
                value=None,
                reason=reason,
                missing_fields=missing,
            )
        else:
            raise AuditDeclarationError(
                "complete unaggregated trajectory fields were declared, but this audit "
                "command has no verified trajectory input to measure; refusing to "
                "report substitute values"
            )

        return RealMaterialAuditResult(
            status=status,
            required_fields=required,
            missing_fields=missing,
            field_evidence=tuple(field_evidence),
            counterexample_frequency=frequency,
            frozen_actor_gradient=gradient,
            no_substitute_values=True,
        )
