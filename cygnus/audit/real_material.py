"""Evidence gate and measurement path for real, unaggregated training rollouts.

The audit command refuses to substitute synthetic finite witnesses or generated
numbers for official rollout evidence.  It owns the canonical list of required
trajectory fields, validates explicitly supplied trajectory records, computes a
transparent counterexample-mechanism frequency and a token-masked behaviour
score surrogate when the required fields are present, and records per-field
capability downgrades when a field is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from cygnus.audit.exact import exact_rational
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

REQUIRED_TRAJECTORY_FIELD_IDS: tuple[str, ...] = tuple(
    item.field_id for item in REQUIRED_TRAJECTORY_FIELDS
)
REQUIRED_TRAJECTORY_FIELD_BY_ID: dict[str, TrajectoryFieldRequirement] = {
    item.field_id: item for item in REQUIRED_TRAJECTORY_FIELDS
}


class TrajectoryInputClass(Enum):
    """Provenance class of explicitly supplied trajectory input files."""

    WITNESS = "witness"
    OFFICIAL = "official"
    UNSPECIFIED = "unspecified"


@dataclass(frozen=True)
class TrajectoryRecord:
    """One explicitly declared rollout record; absent fields stay None."""

    question: str | None = None
    group: str | None = None
    solve_segment: str | None = None
    confidence: Fraction | None = None
    outcome: Fraction | None = None
    reward_components: tuple[tuple[str, Fraction], ...] | None = None
    token: tuple[str, ...] | None = None
    logprob: tuple[Fraction, ...] | None = None
    mask: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("question", "group", "solve_segment"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise AuditDeclarationError(f"trajectory {name} must be a non-empty string")
        if self.confidence is not None:
            confidence = exact_rational.parse(self.confidence, "confidence")
            if not 0 <= confidence <= 1:
                raise AuditDeclarationError("trajectory confidence must lie in [0,1]")
            object.__setattr__(self, "confidence", confidence)
        if self.outcome is not None:
            outcome = exact_rational.parse(self.outcome, "outcome")
            if not 0 <= outcome <= 1:
                raise AuditDeclarationError("trajectory outcome must lie in [0,1]")
            object.__setattr__(self, "outcome", outcome)
        if self.reward_components is not None:
            if not self.reward_components:
                raise AuditDeclarationError(
                    "trajectory reward_components must contain at least one component"
                )
            seen: set[str] = set()
            normalized = []
            for name, value in self.reward_components:
                if not isinstance(name, str) or not name:
                    raise AuditDeclarationError(
                        "reward_components names must be non-empty strings"
                    )
                if name in seen:
                    raise AuditDeclarationError(
                        f"duplicate reward component {name!r}"
                    )
                seen.add(name)
                normalized.append((name, exact_rational.parse(value, f"reward_components.{name}")))
            object.__setattr__(self, "reward_components", tuple(normalized))
        if self.token is not None:
            if not self.token or any(not isinstance(item, str) or not item for item in self.token):
                raise AuditDeclarationError("trajectory token must be a non-empty string list")
        if self.logprob is not None:
            values = tuple(exact_rational.parse(item, "logprob") for item in self.logprob)
            if any(value > 0 for value in values):
                raise AuditDeclarationError("trajectory logprob values must be <= 0")
            object.__setattr__(self, "logprob", values)
        if self.mask is not None:
            if any(type(item) is not int or item not in (0, 1) for item in self.mask):
                raise AuditDeclarationError("trajectory mask must contain only 0/1 integers")
        present_shapes = [
            len(value)
            for value in (self.token, self.logprob, self.mask)
            if value is not None
        ]
        if len(set(present_shapes)) > 1:
            raise AuditDeclarationError(
                "trajectory token/logprob/mask lengths must agree when present"
            )

    @property
    def present_fields(self) -> tuple[str, ...]:
        names = (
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
        return tuple(name for name in names if getattr(self, name) is not None)

    @property
    def reward_total(self) -> Fraction:
        if self.reward_components is None:
            raise AuditDeclarationError("reward_components are absent")
        return sum((value for _, value in self.reward_components), Fraction(0))


@dataclass(frozen=True)
class TrajectoryInputFile:
    """One loaded trajectory input file with its verified content hash."""

    name: str
    sha256: str
    records: tuple[TrajectoryRecord, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise AuditDeclarationError("trajectory input name must be non-empty")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise AuditDeclarationError("trajectory input sha256 must be lowercase hex")
        if not self.records:
            raise AuditDeclarationError(
                f"trajectory input {self.name!r} contains no records; cannot audit"
            )


@dataclass(frozen=True)
class TrajectoryMaterial:
    """All explicitly supplied trajectory inputs and their provenance class."""

    input_class: TrajectoryInputClass
    files: tuple[TrajectoryInputFile, ...]

    def __post_init__(self) -> None:
        if not self.files:
            raise AuditDeclarationError("trajectory material requires at least one input file")
        names = [item.name for item in self.files]
        if len(set(names)) != len(names):
            raise AuditDeclarationError("trajectory input names must be unique")

    @property
    def records(self) -> tuple[TrajectoryRecord, ...]:
        return tuple(record for item in self.files for record in item.records)

    @property
    def input_hashes(self) -> tuple[str, ...]:
        return tuple(item.sha256 for item in self.files)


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
        unknown = [field for field in self.available_fields if field not in REQUIRED_TRAJECTORY_FIELD_BY_ID]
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
            for field_id in REQUIRED_TRAJECTORY_FIELD_IDS
            if field_id not in self.available_fields
        )


@dataclass(frozen=True)
class RealMaterialDeclaration:
    """Researcher's declaration of audited material sources and trajectory inputs."""

    study_id: str
    sources: tuple[RealMaterialSource, ...]
    trajectory_inputs: tuple[str, ...] = ()
    trajectory_input_class: TrajectoryInputClass = TrajectoryInputClass.UNSPECIFIED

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
    present_record_count: int | None = None
    record_count: int | None = None


@dataclass(frozen=True)
class MechanismGroupObservation:
    group_id: str
    question: str
    segment_count: int
    reward_optimal_segment: str
    accuracy_optimal_segment: str
    reward_optimal_accuracy: str
    accuracy_optimal_accuracy: str
    strict_accuracy_inversion: bool
    mean_confidence_by_segment: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class MeasurementEvidence:
    status: str
    value: str | None
    reason: str
    missing_fields: tuple[str, ...]
    definition: str = ""
    summary: tuple[tuple[str, str], ...] = ()
    per_group: tuple[MechanismGroupObservation, ...] = ()
    token_contributions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RealMaterialAuditResult:
    status: str
    required_fields: tuple[str, ...]
    missing_fields: tuple[str, ...]
    field_evidence: tuple[FieldEvidence, ...]
    counterexample_frequency: MeasurementEvidence
    frozen_actor_gradient: MeasurementEvidence
    no_substitute_values: bool = True
    record_count: int = 0
    input_class: TrajectoryInputClass = TrajectoryInputClass.UNSPECIFIED
    official_real_data_supplied: bool = False


class CounterexampleFrequencyMeasurer:
    """Measures per-group reward-optimal versus accuracy-optimal inversion."""

    REQUIRED_FIELDS = (
        "question",
        "group",
        "solve_segment",
        "confidence",
        "outcome",
        "reward_components",
    )

    DEFINITION = (
        "按 group 分组；在每个组内按 solve_segment 计算平均总奖励（reward_components "
        "精确求和）与平均 outcome。奖励最优段指平均总奖励最大的段（并列取段名 "
        "字典序最小者），准确率最优段指平均 outcome 最大的段（并列取字典序最小者）。"
        "若奖励最优段的平均 outcome 严格低于准确率最优段的平均 outcome，则该组记为"
        "发生严格正确率倒置；频率 = 倒置组数 / 含至少两个不同解题段的组数。"
    )

    def measure(
        self,
        records: tuple[TrajectoryRecord, ...],
        missing_fields: tuple[str, ...],
    ) -> MeasurementEvidence:
        missing = tuple(field for field in self.REQUIRED_FIELDS if field in missing_fields)
        if missing:
            return MeasurementEvidence(
                status="insufficient_evidence",
                value=None,
                reason=(
                    "反例机制频率所需字段缺失，逐字段降级为 insufficient_evidence："
                    + ", ".join(missing)
                    + "。不生成替代数值。"
                ),
                missing_fields=missing,
                definition=self.DEFINITION,
            )
        groups: dict[str, list[TrajectoryRecord]] = {}
        for record in records:
            if record.group is None or record.question is None or record.solve_segment is None:
                raise AuditDeclarationError("frequency field presence check failed")
            groups.setdefault(record.group, []).append(record)
        observations: list[MechanismGroupObservation] = []
        eligible = 0
        inverted = 0
        for group_id in sorted(groups):
            members = groups[group_id]
            questions = {record.question for record in members}
            if len(questions) != 1:
                raise AuditDeclarationError(
                    f"group {group_id!r} maps to multiple question ids: {sorted(questions)}"
                )
            segments = sorted({record.solve_segment for record in members if record.solve_segment is not None})
            if len(segments) < 2:
                continue
            eligible += 1
            means: dict[str, tuple[Fraction, Fraction, Fraction]] = {}
            for segment in segments:
                segment_rows = [record for record in members if record.solve_segment == segment]
                if any(record.outcome is None or record.confidence is None for record in segment_rows):
                    raise AuditDeclarationError("frequency field presence check failed")
                total_reward = sum((record.reward_total for record in segment_rows), Fraction(0))
                total_outcome = sum((record.outcome for record in segment_rows), Fraction(0))
                total_confidence = sum((record.confidence for record in segment_rows), Fraction(0))
                count = len(segment_rows)
                means[segment] = (
                    total_reward / count,
                    total_outcome / count,
                    total_confidence / count,
                )
            reward_value = max(means[segment][0] for segment in segments)
            reward_segment = min(
                segment for segment in segments if means[segment][0] == reward_value
            )
            accuracy_value = max(means[segment][1] for segment in segments)
            accuracy_segment = min(
                segment for segment in segments if means[segment][1] == accuracy_value
            )
            strict = means[reward_segment][1] < means[accuracy_segment][1]
            if strict:
                inverted += 1
            observations.append(
                MechanismGroupObservation(
                    group_id=group_id,
                    question=next(iter(questions)),
                    segment_count=len(segments),
                    reward_optimal_segment=reward_segment,
                    accuracy_optimal_segment=accuracy_segment,
                    reward_optimal_accuracy=str(means[reward_segment][1]),
                    accuracy_optimal_accuracy=str(means[accuracy_segment][1]),
                    strict_accuracy_inversion=strict,
                    mean_confidence_by_segment=tuple(
                        (segment, str(means[segment][2])) for segment in segments
                    ),
                )
            )
        if eligible == 0:
            return MeasurementEvidence(
                status="insufficient_evidence",
                value=None,
                reason=(
                    "已加载轨迹中没有含至少两个不同解题段的 group，无法测量"
                    "跨解题段正确率倒置频率；不生成替代数值。"
                ),
                missing_fields=(),
                definition=self.DEFINITION,
                per_group=tuple(observations),
            )
        value = str(Fraction(inverted, eligible))
        return MeasurementEvidence(
            status="measured",
            value=value,
            reason=(
                f"在 {eligible} 个可判定 group 中测得严格正确率倒置 {inverted} 个"
                f"（频率 {value}）；按声明字段与精确定义计算。"
            ),
            missing_fields=(),
            definition=self.DEFINITION,
            summary=(
                ("inverted_group_count", str(inverted)),
                ("eligible_group_count", str(eligible)),
                ("definition", self.DEFINITION),
            ),
            per_group=tuple(observations),
        )


class FrozenActorGradientMeasurer:
    """Recomputes an exact token-masked behaviour-policy score surrogate."""

    REQUIRED_FIELDS = (
        "group",
        "reward_components",
        "token",
        "logprob",
        "mask",
    )

    DEFINITION = (
        "对每条 rollout r，奖励 R_r = 所声明 reward_components 的精确和，组内均值基线 "
        "b_g = mean_{r in g} R_r，优势 A_r = R_r - b_g；masked score "
        "s_r = sum_t mask_{r,t} * logprob_{r,t}。冻结行为策略 score 代理梯度 "
        "G = (1/|groups|) * sum_g (1/K_g) * sum_{r in g} A_r * s_r，"
        "并按 token 汇总 G_token = (1/|groups|) * sum_g (1/K_g) * "
        "sum_{r in g} A_r * sum_{t: token_{r,t}=token} mask_{r,t} * logprob_{r,t}。"
        "该量从声明的行为 log-prob、token 与 mask 精确复算，是 score 加权代理统计，"
        "不包含模型参数 Jacobian，也不是训练更新。"
    )

    def measure(
        self,
        records: tuple[TrajectoryRecord, ...],
        missing_fields: tuple[str, ...],
    ) -> MeasurementEvidence:
        missing = tuple(field for field in self.REQUIRED_FIELDS if field in missing_fields)
        if missing:
            return MeasurementEvidence(
                status="insufficient_evidence",
                value=None,
                reason=(
                    "冻结 actor 梯度复算所需字段缺失，逐字段降级为 insufficient_evidence："
                    + ", ".join(missing)
                    + "。不生成替代数值。"
                ),
                missing_fields=missing,
                definition=self.DEFINITION,
            )
        groups: dict[str, list[TrajectoryRecord]] = {}
        for record in records:
            if record.group is None:
                raise AuditDeclarationError("gradient field presence check failed")
            groups.setdefault(record.group, []).append(record)
        contributions: dict[str, Fraction] = {}
        masked_token_count = 0
        rollout_count = 0
        gradient = Fraction(0)
        for group_id in sorted(groups):
            members = groups[group_id]
            rewards = [record.reward_total for record in members]
            baseline = sum(rewards, Fraction(0)) / len(members)
            scale = Fraction(1, len(groups) * len(members))
            for record in members:
                if (
                    record.token is None
                    or record.logprob is None
                    or record.mask is None
                ):
                    raise AuditDeclarationError("gradient field presence check failed")
                if not (
                    len(record.token) == len(record.logprob) == len(record.mask)
                ):
                    raise AuditDeclarationError(
                        "trajectory token/logprob/mask lengths must agree when present"
                    )
                advantage = record.reward_total - baseline
                rollout_count += 1
                for token, logprob, mask in zip(
                    record.token, record.logprob, record.mask
                ):
                    if mask == 0:
                        continue
                    masked_token_count += 1
                    contribution = advantage * logprob * scale
                    gradient += contribution
                    contributions[token] = (
                        contributions.get(token, Fraction(0)) + contribution
                    )
        if not groups:
            raise AuditDeclarationError("trajectory material contains no groups")
        token_contributions = tuple(
            (token, str(value)) for token, value in sorted(contributions.items())
        )
        return MeasurementEvidence(
            status="measured",
            value=str(gradient),
            reason=(
                f"从 {len(groups)} 个 group、{rollout_count} 条 rollout 与 "
                f"{masked_token_count} 个参与 mask 的 token 精确复算 score 代理梯度 "
                f"{gradient}；定义与限制见 definition。"
            ),
            missing_fields=(),
            definition=self.DEFINITION,
            summary=(
                ("group_count", str(len(groups))),
                ("rollout_count", str(rollout_count)),
                ("masked_token_count", str(masked_token_count)),
                ("gradient_scope", "frozen_behavior_score_surrogate_without_model_jacobian"),
            ),
            token_contributions=token_contributions,
        )


class RealMaterialAuditor:
    """Evaluates whether supplied trajectory evidence can support measurements."""

    def audit(
        self,
        declaration: RealMaterialDeclaration,
        material: TrajectoryMaterial | None = None,
    ) -> RealMaterialAuditResult:
        if declaration.trajectory_inputs and material is None:
            raise AuditDeclarationError(
                "trajectory inputs were declared without loaded verified material"
            )
        if material is not None and tuple(item.name for item in material.files) != declaration.trajectory_inputs:
            raise AuditDeclarationError(
                "loaded trajectory inputs must match the declaration names exactly"
            )
        trajectory_sources = tuple(
            source for source in declaration.sources if source.unaggregated_training_rollout
        )
        if trajectory_sources and material is None:
            raise AuditDeclarationError(
                "a source claiming unaggregated training rollouts requires a verified "
                "trajectory input hash"
            )

        required = REQUIRED_TRAJECTORY_FIELD_IDS
        if material is None:
            record_count = 0
            present_counts = {field: 0 for field in required}
            present_fields: set[str] = set()
        else:
            records = material.records
            record_count = len(records)
            present_counts = {
                field: sum(1 for record in records if field in record.present_fields)
                for field in required
            }
            present_fields = {
                field for field, count in present_counts.items() if count == record_count
            }
        missing = tuple(field for field in required if field not in present_fields)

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
                        requirement.field_id in present_fields
                    ),
                    providing_sources=providers,
                    capability_downgrade=requirement.capability_downgrade,
                    present_record_count=(
                        present_counts[requirement.field_id] if material is not None else None
                    ),
                    record_count=record_count if material is not None else None,
                )
            )

        if material is None:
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
            return RealMaterialAuditResult(
                status="insufficient_evidence",
                required_fields=required,
                missing_fields=missing,
                field_evidence=tuple(field_evidence),
                counterexample_frequency=frequency,
                frozen_actor_gradient=gradient,
                no_substitute_values=True,
                record_count=0,
                input_class=declaration.trajectory_input_class,
                official_real_data_supplied=False,
            )

        records = material.records
        frequency = CounterexampleFrequencyMeasurer().measure(records, missing)
        gradient = FrozenActorGradientMeasurer().measure(records, missing)
        fully_measured = (
            frequency.status == "measured" and gradient.status == "measured"
        )
        if fully_measured:
            status = "measured"
        elif frequency.status == "measured" or gradient.status == "measured":
            status = "partially_measured"
        else:
            status = "insufficient_evidence"
        return RealMaterialAuditResult(
            status=status,
            required_fields=required,
            missing_fields=missing,
            field_evidence=tuple(field_evidence),
            counterexample_frequency=frequency,
            frozen_actor_gradient=gradient,
            no_substitute_values=True,
            record_count=record_count,
            input_class=material.input_class,
            official_real_data_supplied=(
                material.input_class is TrajectoryInputClass.OFFICIAL
            ),
        )
