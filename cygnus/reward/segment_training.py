"""Independent solve and scoring training rows and their GRPO advantages.

The rubric-rlcr-st arm trains two kinds of rows in one shared actor update:
solve rows keep the paper reward shape (format gate, correctness, Brier term
from the paired scoring segment), and scoring rows receive the pure Brier term
from the scoring training gate. Invalid or truncated scoring rows keep zero
reward and a zero loss mask, but remain in their scoring group's statistics
and diagnostics.

``GrpoAdvantageEstimator`` computes mean-centred GRPO advantages separately
for each ``(question group, segment type)`` group. It rejects a uid group that
mixes segment types instead of producing a mixed advantage, returns zero (not
NaN) for an all-equal reward group, and never imputes or fabricates an
advantage for a missing pair or an empty group.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.model import ParseStatus
from cygnus.reward.reflective import (
    ScoringGateFailure,
    ScoringGateVerdict,
    ScoringTrainingGate,
)
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.scoring_arm import (
    DualSegmentSample,
    SegmentTrajectory,
    SegmentType,
)
from cygnus.reward.shape import (
    PAPER_BRIER_COEFFICIENT,
    PaperRewardShape,
    RewardShape,
)


@dataclass(frozen=True)
class SegmentDiagnostics:
    """Per-row facts used by telemetry and by the segment loss."""

    outcome: int
    confidence: float | None
    parse_status: ParseStatus
    failure_reason: ScoringGateFailure | None
    truncated: bool
    accepted: bool
    advantage: float | None = None


@dataclass(frozen=True)
class SegmentTrainingRow:
    """One solve or scoring training row with its reward and loss mask."""

    trajectory: SegmentTrajectory
    reward: float
    loss_mask: tuple[int, ...]
    diagnostics: SegmentDiagnostics
    group_uid: str | None = None

    def __post_init__(self) -> None:
        loss_mask = tuple(int(flag) for flag in self.loss_mask)
        object.__setattr__(self, "loss_mask", loss_mask)
        reward = float(self.reward)
        if not math.isfinite(reward):
            raise ValueError(f"segment reward must be finite, got {reward!r}")
        object.__setattr__(self, "reward", reward)
        if len(loss_mask) != len(self.trajectory.response_ids):
            raise ValueError(
                "loss_mask and response_ids must have the same length: "
                f"{len(loss_mask)} != {len(self.trajectory.response_ids)}"
            )
        if any(flag not in (0, 1) for flag in loss_mask):
            raise ValueError("loss_mask entries must be 0 or 1")
        if any(
            loss > mask
            for loss, mask in zip(loss_mask, self.trajectory.response_mask)
        ):
            raise ValueError("loss_mask must be a subset of response_mask")
        if self.group_uid is not None and not self.group_uid:
            raise ValueError("group_uid must not be empty")

    @property
    def uid(self) -> str:
        """The GRPO group key: the explicit uid or the trajectory's group."""
        return self.group_uid or self.trajectory.training_uid

    @property
    def segment_type(self) -> SegmentType:
        return self.trajectory.segment_type

    @property
    def question_group(self) -> str:
        return self.trajectory.question_group

    @property
    def source_rollout_id(self) -> str:
        return self.trajectory.source_rollout_id

    @property
    def training_uid(self) -> str:
        return self.trajectory.training_uid

    @property
    def effective_tokens(self) -> int:
        """How many response tokens enter the segment's loss."""
        return sum(self.loss_mask)

    @property
    def prompt_ids(self) -> tuple[int, ...]:
        return self.trajectory.prompt_ids

    @property
    def response_ids(self) -> tuple[int, ...]:
        return self.trajectory.response_ids

    @property
    def old_logprobs(self) -> tuple[float, ...] | None:
        return self.trajectory.old_logprobs

    @property
    def advantage(self) -> float | None:
        return self.diagnostics.advantage


@dataclass(frozen=True)
class SegmentSampleInput:
    """One rollout's dual-segment texts and identity for row construction."""

    solve: SegmentTrajectory
    scoring: SegmentTrajectory | None
    question: str
    solve_text: str
    scoring_text: str | None
    gold_answer: str

    def __post_init__(self) -> None:
        if self.solve.segment_type is not SegmentType.SOLVE:
            raise ValueError("the solve trajectory must have segment_type=solve")
        if self.scoring is None:
            if self.scoring_text is not None:
                raise ValueError(
                    "scoring_text requires a paired scoring trajectory"
                )
            return
        if self.scoring_text is None:
            raise ValueError(
                "a scoring trajectory requires its scoring_text"
            )
        DualSegmentSample(solve=self.solve, scoring=self.scoring)


@dataclass(frozen=True)
class SegmentTrainingBatch:
    """The two row types built from one batch of dual-segment rollouts."""

    solve_rows: tuple[SegmentTrainingRow, ...]
    scoring_rows: tuple[SegmentTrainingRow, ...]
    missing_pairs: tuple[str, ...] = ()


class SegmentTrainingRowBuilder:
    """Turn dual-segment rollouts into solve and scoring training rows."""

    def __init__(
        self,
        format_rule: FormatRule | None = None,
        answer_extractor: AnswerExtractor | None = None,
        outcome_judge: OutcomeJudge | None = None,
        reward_formula: RewardFormula | None = None,
        gate: ScoringTrainingGate | None = None,
        shape: RewardShape | None = None,
    ) -> None:
        self.format_rule = format_rule or FormatRule()
        self.answer_extractor = answer_extractor or AnswerExtractor()
        self.outcome_judge = outcome_judge or OutcomeJudge()
        self.reward_formula = reward_formula or RewardFormula()
        self.gate = gate or ScoringTrainingGate(self.reward_formula)
        self.shape = shape or PaperRewardShape(
            PAPER_BRIER_COEFFICIENT, self.reward_formula
        )

    def build(
        self, samples: Sequence[SegmentSampleInput]
    ) -> SegmentTrainingBatch:
        """Build one solve row and, when paired, one scoring row per sample."""
        solve_rows: list[SegmentTrainingRow] = []
        scoring_rows: list[SegmentTrainingRow] = []
        missing_pairs: list[str] = []
        for sample in samples:
            solve_row, scoring_row = self._rows(sample)
            solve_rows.append(solve_row)
            if scoring_row is None:
                missing_pairs.append(sample.solve.source_rollout_id)
            else:
                scoring_rows.append(scoring_row)
        return SegmentTrainingBatch(
            solve_rows=tuple(solve_rows),
            scoring_rows=tuple(scoring_rows),
            missing_pairs=tuple(missing_pairs),
        )

    def _rows(
        self, sample: SegmentSampleInput
    ) -> tuple[SegmentTrainingRow, SegmentTrainingRow | None]:
        format_valid = self.format_rule.accepts(sample.solve_text, "ta")
        if format_valid:
            answer = self.answer_extractor.last_answer(sample.solve_text)
            outcome = int(
                answer is not None
                and self.outcome_judge.is_correct(sample.gold_answer, answer)
            )
        else:
            outcome = 0
        verdict = self._verdict(sample, outcome)
        confidence = (
            verdict.confidence
            if verdict is not None and verdict.accepted
            else None
        )
        composition = self.shape.compose(format_valid, outcome, confidence)
        solve_loss_mask = sample.solve.response_mask
        solve_row = SegmentTrainingRow(
            trajectory=sample.solve,
            reward=composition.reward,
            loss_mask=solve_loss_mask,
            diagnostics=SegmentDiagnostics(
                outcome=outcome,
                confidence=confidence,
                parse_status=ParseStatus.NOT_APPLICABLE,
                failure_reason=None,
                truncated=sample.solve.truncated,
                accepted=format_valid,
            ),
        )
        if sample.scoring is None or verdict is None:
            return solve_row, None
        scoring_loss_mask = tuple(
            flag * verdict.loss_mask for flag in sample.scoring.response_mask
        )
        scoring_row = SegmentTrainingRow(
            trajectory=sample.scoring,
            reward=verdict.reward,
            loss_mask=scoring_loss_mask,
            diagnostics=SegmentDiagnostics(
                outcome=outcome,
                confidence=verdict.confidence,
                parse_status=(
                    ParseStatus.SUCCESS
                    if verdict.accepted
                    else ParseStatus.FAILED
                ),
                failure_reason=verdict.failure_reason,
                truncated=verdict.truncated,
                accepted=verdict.accepted,
            ),
        )
        return solve_row, scoring_row

    def _verdict(
        self, sample: SegmentSampleInput, outcome: int
    ) -> ScoringGateVerdict | None:
        if sample.scoring is None or sample.scoring_text is None:
            return None
        return self.gate.evaluate(
            sample.scoring_text,
            outcome=outcome,
            truncated=sample.scoring.truncated,
        )


@dataclass(frozen=True)
class SegmentGroupTelemetry:
    """Per-group statistics for one segment type of one question."""

    uid: str
    question_group: str
    segment_type: SegmentType
    total: int
    effective_tokens: int
    reward_mean: float
    advantage_mean: float
    nonzero_advantage_proportion: float
    unique_confidences: int
    accepted: int
    parse_failures: int
    truncated: int


@dataclass(frozen=True)
class SegmentAdvantageResult:
    """Rows with their group-centred advantage plus per-group telemetry."""

    rows: tuple[SegmentTrainingRow, ...]
    groups: tuple[SegmentGroupTelemetry, ...]


class GrpoAdvantageEstimator:
    """Mean-centred GRPO advantages per ``(question group, segment type)``.

    This matches ``algorithm.norm_adv_by_std_in_grpo=false``: the advantage is
    the reward minus the group mean, with no standard-deviation division. A
    group whose rewards are all equal receives exactly zero advantage instead
    of a floating-point residue or NaN. A uid group that mixes segment types
    or question groups is rejected.
    """

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_advantage_sum_zero",
        ),
        relation=Relation(
            id="training.segment_training.compute.segment_advantage_sum_zero",
            property="Advantages sum to zero per uid in exact arithmetic.",
            conditions=(Condition("domain", "Each nonempty uid has one question and one segment type."),),
            mapping={
                "rows": "rows grouped by uid, including masked rows",
            },
            tests=(
                "tests/reward/test_segment_training.py::TestSegmentTraining::test_invalid_scoring_rows_stay_in_group_statistics_and_diagnostics",
                "tests/reward/test_segment_training.py::TestSegmentTraining::test_solve_and_scoring_rows_of_one_question_get_independent_advantages",
            ),
        ),
    )
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_zero_mask_retains_reward",
        ),
        relation=Relation(
            id="training.segment_training.compute.segment_zero_mask_retains_reward",
            property="The constructed zero-mask row retains its reward. Python tests check group statistics.",
            conditions=(Condition("domain", "All tokens in the row are masked."),),
            mapping={
                "reward": "row.reward",
                "tokens": "response positions",
            },
            tests=(
                "tests/reward/test_segment_training.py::TestSegmentTraining::test_invalid_scoring_rows_stay_in_group_statistics_and_diagnostics",
            ),
        ),
    )
    def compute(
        self, rows: Sequence[SegmentTrainingRow]
    ) -> SegmentAdvantageResult:
        rows = tuple(rows)
        order: list[str] = []
        grouped: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            uid = row.uid
            if uid not in grouped:
                order.append(uid)
                grouped[uid] = []
            grouped[uid].append(index)
        advantages: dict[int, float] = {}
        groups: list[SegmentGroupTelemetry] = []
        for uid in order:
            indices = grouped[uid]
            group = [rows[index] for index in indices]
            self._validate_group(uid, group)
            centered = self._centered_rewards(group)
            for index, advantage in zip(indices, centered):
                advantages[index] = advantage
            groups.append(self._telemetry(uid, group, centered))
        updated = tuple(
            replace(
                row,
                diagnostics=replace(
                    row.diagnostics, advantage=advantages[index]
                ),
            )
            for index, row in enumerate(rows)
        )
        return SegmentAdvantageResult(rows=updated, groups=tuple(groups))

    def _validate_group(
        self, uid: str, group: Sequence[SegmentTrainingRow]
    ) -> None:
        segment_types = {row.segment_type for row in group}
        if len(segment_types) > 1:
            described = ", ".join(
                sorted(segment_type.value for segment_type in segment_types)
            )
            raise ValueError(
                f"uid group {uid!r} mixes segment types ({described}): solve "
                "and scoring rows must form separate GRPO groups"
            )
        question_groups = {row.question_group for row in group}
        if len(question_groups) > 1:
            described = ", ".join(sorted(question_groups))
            raise ValueError(
                f"uid group {uid!r} mixes question groups ({described}): one "
                "GRPO group must belong to one question"
            )

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_centered_sum",
        ),
        relation=Relation(
            id="training.segment_training.centered_rewards.segment_centered_sum",
            property="Subtract the same mean from each reward.",
            conditions=(Condition("domain", "Nonempty homogeneous uid group, including ties."),),
            mapping={
                "rewards": "group row rewards",
                "constant": "group mean",
            },
            tests=(
                "tests/reward/test_segment_training.py::TestSegmentTraining::test_solve_and_scoring_rows_of_one_question_get_independent_advantages",
                "tests/reward/test_segment_training.py::TestSegmentTraining::test_identical_rewards_give_zero_advantage_not_nan",
            ),
        ),
    )
    def _centered_rewards(
        self, group: Sequence[SegmentTrainingRow]
    ) -> list[float]:
        rewards = [row.reward for row in group]
        if all(reward == rewards[0] for reward in rewards):
            return [0.0] * len(rewards)
        mean = sum(rewards) / len(rewards)
        return [reward - mean for reward in rewards]

    def _telemetry(
        self,
        uid: str,
        group: Sequence[SegmentTrainingRow],
        centered: Sequence[float],
    ) -> SegmentGroupTelemetry:
        first = group[0]
        rewards = [row.reward for row in group]
        confidences = {
            row.diagnostics.confidence
            for row in group
            if row.diagnostics.accepted
            and row.diagnostics.confidence is not None
        }
        return SegmentGroupTelemetry(
            uid=uid,
            question_group=first.question_group,
            segment_type=first.segment_type,
            total=len(group),
            effective_tokens=sum(row.effective_tokens for row in group),
            reward_mean=sum(rewards) / len(rewards),
            advantage_mean=sum(centered) / len(centered),
            nonzero_advantage_proportion=(
                sum(1 for advantage in centered if advantage != 0.0)
                / len(centered)
            ),
            unique_confidences=len(confidences),
            accepted=sum(1 for row in group if row.diagnostics.accepted),
            parse_failures=sum(
                1
                for row in group
                if row.diagnostics.parse_status is ParseStatus.FAILED
                and row.diagnostics.failure_reason
                is not ScoringGateFailure.TRUNCATED
            ),
            truncated=sum(1 for row in group if row.diagnostics.truncated),
        )
