"""#28 的纯离线 health confidence 与 paired 分析。

公共 API
--------

``HealthConfidenceAnalysis().analyze(records)`` 接收同一 checkpoint 的 #26
``HealthAuditRecord``，返回 ``ConfidenceAnalysis``：

- ``distributions.correct/incorrect``：final confidence 的固定十档直方图、
  ECDF、组内 rollout 数和 confidence 缺失数。
- ``response_level``：委托 ``Calibrator`` 的原 response-level AUROC、
  confidence 去重与 ties 计数、条件排序敏感性统计。重复值比例的分母是
  confidence 非空的全部 rollout；跨 outcome tied pair 比例的分母是
  ``positive_count * negative_count``。
- ``question_supplement``：按 ``question_hash`` 聚合的补充统计，包含连续
  平均 outcome 的 ``mean_outcome_auroc`` 和纯正确/错误题目的
  ``binary_outcome_auroc``；均不替代 response-level AUROC。
- ``reask_comparison``：initial、scored 和 final 三阶段并列排序。final
  保留现有 health 的组内填补后口径。

``HealthConfidenceAnalysis().compare(before, after)`` 按
``(question_hash, rollout_index)`` 返回 gained、lost、unchanged 和 missing。
缺失记录不转为 incorrect。gained/lost 的 ``decompositions`` 分别汇总
before/after 的 format、parse、reask、solve/scoring finish reason 和长度桶。
长度桶为 0–255、256–511、512–1023、1024–2047、2048–4095、4096+ token。

两个结果的 ``as_row()`` 都返回可 JSON 序列化的机器可读输出。这里不实现
cluster bootstrap，不读取文件或训练诊断，也不生成任何趋势预测。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.calibration import Calibrator


class HealthAuditRecord(Protocol):
    """Structural saved-audit fields consumed by the inner confidence rules."""

    question_hash: str
    rollout_index: int
    outcome_train: int
    confidence_initial: float | None
    confidence_scored: float | None
    confidence_final: float | None
    reask_used: bool
    format_valid: bool
    parse_status: str
    scoring_parse_status: str
    solve_token_count: int
    solve_finish_reason: str | None
    scoring_finish_reason: str | None

    def as_row(self) -> dict[str, object]: ...


CONDITIONAL_RANKING_DEFINITION = (
    "concordant / (concordant + discordant), excluding tied cross-outcome "
    "pairs; sensitivity-only and does not replace response-level AUROC"
)
DUPLICATE_CONFIDENCE_DEFINITION = (
    "rollouts whose confidence_final value occurs more than once in this "
    "checkpoint / all rollouts with a non-None confidence_final"
)


@dataclass(frozen=True)
class ConfidenceRanking:
    """response-level 排序、ties 与独立标记的敏感性统计。"""

    status: str
    response_count: int
    positive_count: int
    negative_count: int
    distinct_confidence_count: int
    duplicate_confidence_rollout_count: int
    duplicate_confidence_rollout_proportion: float | None
    duplicate_confidence_definition: str
    cross_outcome_pair_count: int
    cross_outcome_tied_pair_count: int
    cross_outcome_tied_pair_proportion: float | None
    concordant_pair_count: int
    discordant_pair_count: int
    conditional_ranking_sensitivity: float | None
    conditional_definition: str
    auroc: float | None


@dataclass(frozen=True)
class ConfidenceAnalysis:
    """单 checkpoint 的公开分析结果。"""

    record_count: int
    response_level: ConfidenceRanking
    distributions: ConfidenceDistributions
    question_supplement: QuestionConfidenceSupplement
    reask_comparison: ReaskConfidenceComparison

    def as_row(self) -> dict[str, object]:
        row = asdict(self)
        for outcome in ("correct", "incorrect"):
            row["distributions"][outcome]["histogram_edges"] = list(
                row["distributions"]["histogram_edges"]
            )
            row["distributions"][outcome]["ecdf"] = [
                dict(point) for point in row["distributions"][outcome]["ecdf"]
            ]
        row["distributions"]["histogram_edges"] = list(
            row["distributions"]["histogram_edges"]
        )
        return row


class ConfidenceRankingAnalysis:
    """直接按逐样本 confidence_final 计算排序，不修改 AUROC 公式。"""

    def __init__(self, calibrator: Calibrator | None = None) -> None:
        self.calibrator = calibrator or Calibrator()

    def analyze(self, records: Sequence[HealthAuditRecord]) -> ConfidenceRanking:
        values = [record.confidence_final for record in records]
        confidences = [value for value in values if value is not None]
        outcomes = [
            record.outcome_train
            for record in records
            if record.confidence_final is not None
        ]
        positive = sum(outcomes)
        negative = len(outcomes) - positive
        frequencies = Counter(confidences)
        positive_by_value = Counter(
            confidence
            for confidence, outcome in zip(confidences, outcomes)
            if outcome == 1
        )
        tied = sum(
            positive_by_value[value] * (frequencies[value] - positive_by_value[value])
            for value in frequencies
        )
        concordant = 0
        discordant = 0
        for positive_confidence, positive_outcome in zip(confidences, outcomes):
            if not positive_outcome:
                continue
            for negative_confidence, negative_outcome in zip(confidences, outcomes):
                if negative_outcome:
                    continue
                if positive_confidence > negative_confidence:
                    concordant += 1
                elif positive_confidence < negative_confidence:
                    discordant += 1
        untied = concordant + discordant
        pair_count = positive * negative
        status = (
            "empty"
            if not confidences
            else "single_class"
            if pair_count == 0
            else "defined"
        )
        return ConfidenceRanking(
            status=status,
            response_count=len(confidences),
            positive_count=positive,
            negative_count=negative,
            distinct_confidence_count=len(frequencies),
            duplicate_confidence_rollout_count=sum(
                count for count in frequencies.values() if count > 1
            ),
            duplicate_confidence_rollout_proportion=(
                sum(count for count in frequencies.values() if count > 1)
                / len(confidences)
                if confidences
                else None
            ),
            duplicate_confidence_definition=DUPLICATE_CONFIDENCE_DEFINITION,
            cross_outcome_pair_count=pair_count,
            cross_outcome_tied_pair_count=tied,
            cross_outcome_tied_pair_proportion=(
                tied / pair_count if pair_count else None
            ),
            concordant_pair_count=concordant,
            discordant_pair_count=discordant,
            conditional_ranking_sensitivity=(concordant / untied if untied else None),
            conditional_definition=CONDITIONAL_RANKING_DEFINITION,
            auroc=self.calibrator.auroc(confidences, outcomes),
        )


class HealthConfidenceAnalysis:
    """供 #29 组合的单 checkpoint 离线分析入口。"""

    def __init__(
        self,
        ranking: ConfidenceRankingAnalysis | None = None,
        distributions: ConfidenceDistributionAnalysis | None = None,
    ) -> None:
        self.ranking = ranking or ConfidenceRankingAnalysis()
        self.distributions = distributions or ConfidenceDistributionAnalysis()
        self.questions = QuestionConfidenceAnalysis()
        self.pairs = PairedCheckpointAnalysisService()
        self.reask = ReaskConfidenceAnalysis()

    def analyze(self, records: Sequence[HealthAuditRecord]) -> ConfidenceAnalysis:
        return ConfidenceAnalysis(
            record_count=len(records),
            response_level=self.ranking.analyze(records),
            distributions=self.distributions.analyze(records),
            question_supplement=self.questions.analyze(records),
            reask_comparison=self.reask.analyze(records),
        )

    def compare(
        self,
        before: Sequence[HealthAuditRecord],
        after: Sequence[HealthAuditRecord],
    ) -> PairedCheckpointAnalysis:
        return self.pairs.compare(before, after)


@dataclass(frozen=True)
class EcdfPoint:
    """一个非重复 confidence 值及其累积计数、比例。"""

    confidence: float
    count: int
    proportion: float


@dataclass(frozen=True)
class OutcomeConfidenceDistribution:
    """单一 outcome 组的 rollout 数、直方图和 ECDF。"""

    rollout_count: int
    confidence_count: int
    missing_confidence_count: int
    histogram: dict[str, int]
    ecdf: tuple[EcdfPoint, ...]


@dataclass(frozen=True)
class ConfidenceDistributions:
    """同一 confidence 口径下的正确与错误 rollout 分布。"""

    confidence_semantics: str
    histogram_edges: tuple[float, ...]
    correct: OutcomeConfidenceDistribution
    incorrect: OutcomeConfidenceDistribution


class ConfidenceDistributionAnalysis:
    """直接枚举逐样本值，生成固定十档直方图和 ECDF。"""

    EDGES = tuple(index / 10 for index in range(11))

    def analyze(self, records: Sequence[HealthAuditRecord]) -> ConfidenceDistributions:
        return ConfidenceDistributions(
            confidence_semantics="final_after_existing_group_imputation",
            histogram_edges=self.EDGES,
            correct=self._outcome(records, 1),
            incorrect=self._outcome(records, 0),
        )

    def _outcome(
        self, records: Sequence[HealthAuditRecord], outcome: int
    ) -> OutcomeConfidenceDistribution:
        group = [record for record in records if record.outcome_train == outcome]
        values = sorted(
            record.confidence_final
            for record in group
            if record.confidence_final is not None
        )
        histogram = {}
        for index in range(len(self.EDGES) - 1):
            lower, upper = self.EDGES[index : index + 2]
            last = index == len(self.EDGES) - 2
            histogram[f"{lower:.1f}-{upper:.1f}"] = sum(
                lower <= value < upper if not last else lower <= value <= upper
                for value in values
            )
        frequencies = Counter(values)
        cumulative = 0
        ecdf = []
        for value, count in sorted(frequencies.items()):
            cumulative += count
            ecdf.append(EcdfPoint(value, cumulative, cumulative / len(values)))
        return OutcomeConfidenceDistribution(
            rollout_count=len(group),
            confidence_count=len(values),
            missing_confidence_count=len(group) - len(values),
            histogram=histogram,
            ecdf=tuple(ecdf),
        )


@dataclass(frozen=True)
class QuestionConfidenceSupplement:
    """按 question 聚合的连续 outcome 排序；不是 response-level AUROC。"""

    question_count: int
    auroc: float | None
    mean_outcome_auroc: float | None
    binary_outcome_auroc: float | None
    binary_outcome_question_count: int
    granularity: str
    is_response_level_auroc: bool
    definition: str


class QuestionConfidenceAnalysis:
    """对每题平均 confidence 与平均 outcome 做补充排序。"""

    def __init__(self, calibrator: Calibrator | None = None) -> None:
        self.calibrator = calibrator or Calibrator()

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.question_mean",
            property="Arithmetic mean of valid final confidences per question.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "valid final confidences per question"},
            tests=(
                "tests/adapters/test_health_confidence.py::TestHealthConfidence::test_question_level_statistics_are_explicitly_supplementary",
            ),
        ),
    )
    def analyze(
        self, records: Sequence[HealthAuditRecord]
    ) -> QuestionConfidenceSupplement:
        questions: dict[str, list[HealthAuditRecord]] = {}
        for record in records:
            if record.confidence_final is not None:
                questions.setdefault(record.question_hash, []).append(record)
        confidences = [
            sum(record.confidence_final for record in group) / len(group)
            for group in questions.values()
        ]
        outcomes = [
            sum(record.outcome_train for record in group) / len(group)
            for group in questions.values()
        ]
        pair_credit = 0.0
        pair_count = 0
        for left in range(len(confidences)):
            for right in range(left + 1, len(confidences)):
                if outcomes[left] == outcomes[right]:
                    continue
                higher_outcome = outcomes[left] > outcomes[right]
                if confidences[left] == confidences[right]:
                    credit = 0.5
                else:
                    higher_confidence = confidences[left] > confidences[right]
                    credit = float(higher_outcome == higher_confidence)
                pair_credit += credit
                pair_count += 1
        binary = [
            (confidence, outcome)
            for confidence, outcome in zip(confidences, outcomes)
            if outcome in (0, 1)
        ]
        mean_outcome_auroc = pair_credit / pair_count if pair_count else None
        return QuestionConfidenceSupplement(
            question_count=len(questions),
            auroc=mean_outcome_auroc,
            mean_outcome_auroc=mean_outcome_auroc,
            binary_outcome_auroc=self.calibrator.auroc(
                [confidence for confidence, _ in binary],
                [int(outcome) for _, outcome in binary],
            ),
            binary_outcome_question_count=len(binary),
            granularity="question_mean_outcome",
            is_response_level_auroc=False,
            definition=(
                "supplementary question-level ranking: one mean confidence "
                "and mean outcome per question_hash; fractional outcomes "
                "compare question pairs, tied scores receive half credit; "
                "never substitutes for response-level AUROC"
            ),
        )


@dataclass(frozen=True)
class RolloutIdentity:
    """跨 checkpoint 的稳定 rollout 配对键。"""

    question_hash: str
    rollout_index: int

    def as_tuple(self) -> tuple[str, int]:
        return self.question_hash, self.rollout_index


@dataclass(frozen=True)
class PairedOutcome:
    """同一身份在两个 checkpoint 的 correctness。"""

    identity: RolloutIdentity
    before_outcome: int
    after_outcome: int
    before: HealthAuditRecord
    after: HealthAuditRecord
    decomposition: dict[str, PairedOutcomeDecomposition]


@dataclass(frozen=True)
class MissingOutcome:
    """一侧缺失的 rollout；present_outcome 不是另一侧的填补值。"""

    identity: RolloutIdentity
    missing_from: str
    present_outcome: int
    present: HealthAuditRecord


@dataclass(frozen=True)
class PairedCheckpointAnalysis:
    """gained/lost/unchanged/missing 的完整、可追踪集合。"""

    pair_key: str
    before_count: int
    after_count: int
    paired_count: int
    counts: dict[str, int]
    gained: tuple[PairedOutcome, ...]
    lost: tuple[PairedOutcome, ...]
    unchanged: tuple[PairedOutcome, ...]
    missing: tuple[MissingOutcome, ...]
    decompositions: dict[str, dict[str, dict[str, dict[str, int]]]]

    def as_row(self) -> dict[str, object]:
        row = asdict(self)
        for kind in ("gained", "lost", "unchanged"):
            for item, pair in zip(row[kind], getattr(self, kind)):
                item["before"] = pair.before.as_row()
                item["after"] = pair.after.as_row()
                item["decomposition"] = {
                    side: decomposition.as_row()
                    for side, decomposition in pair.decomposition.items()
                }
        for item, missing in zip(row["missing"], self.missing):
            item["present"] = missing.present.as_row()
        return row


class PairedCheckpointAnalysisService:
    """按 question 与采样位置对齐 outcome，缺失不算 incorrect。"""

    def compare(
        self,
        before: Sequence[HealthAuditRecord],
        after: Sequence[HealthAuditRecord],
    ) -> PairedCheckpointAnalysis:
        decomposition = PairedDecompositionPolicy()
        before_by_key = self._identities(before)
        after_by_key = self._identities(after)
        gained, lost, unchanged = [], [], []
        for key in sorted(before_by_key.keys() & after_by_key.keys()):
            previous, current = before_by_key[key], after_by_key[key]
            identity = RolloutIdentity(*key)
            pair = PairedOutcome(
                identity,
                previous.outcome_train,
                current.outcome_train,
                previous,
                current,
                {
                    "before": decomposition.decompose(identity, previous),
                    "after": decomposition.decompose(identity, current),
                },
            )
            if pair.before_outcome == 0 and pair.after_outcome == 1:
                gained.append(pair)
            elif pair.before_outcome == 1 and pair.after_outcome == 0:
                lost.append(pair)
            else:
                unchanged.append(pair)
        missing = [
            MissingOutcome(
                RolloutIdentity(*key),
                "after" if key in before_by_key else "before",
                (
                    before_by_key[key].outcome_train
                    if key in before_by_key
                    else after_by_key[key].outcome_train
                ),
                before_by_key.get(key) or after_by_key[key],
            )
            for key in sorted(before_by_key.keys() ^ after_by_key.keys())
        ]
        decompositions = {
            kind: self._decomposition_totals(items)
            for kind, items in (("gained", gained), ("lost", lost))
        }
        return PairedCheckpointAnalysis(
            pair_key="(question_hash, rollout_index)",
            before_count=len(before),
            after_count=len(after),
            paired_count=len(gained) + len(lost) + len(unchanged),
            counts={
                "gained": len(gained),
                "lost": len(lost),
                "unchanged": len(unchanged),
                "missing": len(missing),
            },
            gained=tuple(gained),
            lost=tuple(lost),
            unchanged=tuple(unchanged),
            missing=tuple(missing),
            decompositions=decompositions,
        )

    def _decomposition_totals(self, pairs):
        return {
            side: {
                field: dict(
                    Counter(
                        self._bucket_key(pair.decomposition[side].values[field])
                        for pair in pairs
                    )
                )
                for field in PairedDecompositionPolicy.BUCKET_FIELDS
            }
            for side in ("before", "after")
        }

    @staticmethod
    def _bucket_key(value) -> str:
        """Keep mixed missing/completed buckets safe for sorted JSON."""
        if value is None:
            return "none"
        if isinstance(value, bool):
            return str(value).lower()
        return str(value)

    def _identities(
        self, records: Sequence[HealthAuditRecord]
    ) -> dict[tuple[str, int], HealthAuditRecord]:
        identities = {}
        for record in records:
            key = (record.question_hash, record.rollout_index)
            if key in identities:
                raise ValueError(
                    f"duplicate checkpoint rollout identity on "
                    f"(question_hash, rollout_index): {key}"
                )
            identities[key] = record
        return identities


@dataclass(frozen=True)
class SolveLengthBucketPolicy:
    """固定的 solve token 桶；边界在公共输出中保留。"""

    edges: tuple[int, ...] = (0, 256, 512, 1024, 2048, 4096)

    def label(self, token_count: int) -> str:
        if token_count < 0:
            raise ValueError("solve_token_count must be >= 0")
        for index in range(len(self.edges) - 1):
            if self.edges[index] <= token_count < self.edges[index + 1]:
                return f"{self.edges[index]}-{self.edges[index + 1] - 1}"
        return f"{self.edges[-1]}+"


@dataclass(frozen=True)
class PairedOutcomeDecomposition:
    """变化前后的类别、所属桶计数和原始 solve token 数。"""

    identity: RolloutIdentity
    values: dict[str, object]
    solve_token_count: int
    length_bucket: str

    @classmethod
    def from_record(
        cls,
        identity: RolloutIdentity,
        record: HealthAuditRecord,
        lengths: SolveLengthBucketPolicy,
    ) -> PairedOutcomeDecomposition:
        bucket = lengths.label(record.solve_token_count)
        return cls(
            identity=identity,
            values={
                "format": record.format_valid,
                "parse": record.parse_status,
                "scoring_parse": record.scoring_parse_status,
                "reask": record.reask_used,
                "solve_finish_reason": record.solve_finish_reason,
                "scoring_finish_reason": record.scoring_finish_reason,
                "solve_length_bucket": bucket,
            },
            solve_token_count=record.solve_token_count,
            length_bucket=bucket,
        )

    def as_row(self) -> dict[str, object]:
        return {
            field: {
                "identity": self.identity.as_tuple(),
                "value": value,
                "count": 1,
            }
            for field, value in self.values.items()
        } | {"solve_token_count": self.solve_token_count}


class PairedDecompositionPolicy:
    """把每条变化转为可聚合的 before/after 分解。"""

    BUCKET_FIELDS = (
        "format",
        "parse",
        "scoring_parse",
        "reask",
        "solve_finish_reason",
        "scoring_finish_reason",
        "solve_length_bucket",
    )

    def __init__(self, lengths: SolveLengthBucketPolicy | None = None) -> None:
        self.lengths = lengths or SolveLengthBucketPolicy()

    def decompose(
        self, identity: RolloutIdentity, record: HealthAuditRecord
    ) -> PairedOutcomeDecomposition:
        return PairedOutcomeDecomposition.from_record(identity, record, self.lengths)


@dataclass(frozen=True)
class ReaskConfidenceComparison:
    """reask 前后完整排序，不改变原 health final confidence。"""

    initial: ConfidenceRanking
    scored: ConfidenceRanking
    final: ConfidenceRanking
    reasked_count: int
    confidence_changed_count: int
    ranking_changed_initial_to_final: bool
    ranking_changed_initial_to_scored: bool
    changed_identities: tuple[tuple[str, int], ...]
    initial_semantics: str
    scored_semantics: str
    final_semantics: str
    replaces_final_health_confidence: bool


class ReaskConfidenceAnalysis:
    """把同一批 outcome 的三个已保存 confidence 阶段并列分析。"""

    def __init__(self, ranking: ConfidenceRankingAnalysis | None = None) -> None:
        self.ranking = ranking or ConfidenceRankingAnalysis()

    def analyze(
        self, records: Sequence[HealthAuditRecord]
    ) -> ReaskConfidenceComparison:
        initial = self._stage(records, "confidence_initial")
        scored = self._stage(records, "confidence_scored")
        final = self._stage(records, "confidence_final")
        changed = tuple(
            (record.question_hash, record.rollout_index)
            for record in sorted(
                records, key=lambda item: (item.question_hash, item.rollout_index)
            )
            if record.reask_used
            and record.confidence_initial != record.confidence_scored
        )
        return ReaskConfidenceComparison(
            initial=initial,
            scored=scored,
            final=final,
            reasked_count=sum(record.reask_used for record in records),
            confidence_changed_count=len(changed),
            ranking_changed_initial_to_final=initial.auroc != final.auroc,
            ranking_changed_initial_to_scored=initial.auroc != scored.auroc,
            changed_identities=changed,
            initial_semantics="first_scoring_parse_before_reask",
            scored_semantics="after_confidence_reask_before_group_imputation",
            final_semantics="final_after_existing_group_imputation",
            replaces_final_health_confidence=False,
        )

    def _stage(
        self, records: Sequence[HealthAuditRecord], field: str
    ) -> ConfidenceRanking:
        return self.ranking.analyze(
            [
                replace(record, confidence_final=getattr(record, field))
                for record in records
            ]
        )
