"""verl adapter for the rubric-rlcr-st solve and scoring training rows.

The synchronous dual-segment rollout (``ScoringTrainingAgentLoop``) records
both trajectories in ``extra_fields``. This adapter turns those recordings
into two independent training rows, expands a rollout batch into one solve row
and one scoring row per rollout with their own prompts, responses, masks, old
logprobs, and GRPO group identity, and routes each row's reward to the solve
paper shape or the scoring Brier term.

Framework tensor assembly stays in this outer module and touches tensors only
through their duck-typed interface; torch is imported lazily when a real torch
tensor is present. The inner reward and advantage policy stays in
``cygnus.reward.segment_training``.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cygnus.adapters.rubric_agent_loop import AgentLoopRolloutRecordFactory
from cygnus.reward.model import ParseStatus
from cygnus.reward.reflective import ScoringGateFailure
from cygnus.reward.rules import RewardFormula
from cygnus.reward.scoring_arm import SegmentTrajectory, SegmentType
from cygnus.reward.segment_training import (
    GrpoAdvantageEstimator,
    SegmentGroupTelemetry,
    SegmentSampleInput,
    SegmentTrainingBatch,
    SegmentTrainingRow,
    SegmentTrainingRowBuilder,
)


@dataclass(frozen=True)
class DualSegmentRollout:
    """One rollout's question, gold answer, and recorded segment fields."""

    question: str
    gold_answer: str
    extra_fields: Mapping[str, Any]


class DualSegmentRolloutReader:
    """Reads a DataProto row's question, gold answer, and extra fields."""

    def __init__(
        self, records: AgentLoopRolloutRecordFactory | None = None
    ) -> None:
        self.records = records or AgentLoopRolloutRecordFactory()

    def read(self, item: Any) -> DualSegmentRollout:
        non_tensor = item.non_tensor_batch
        record = self.records.create(dict(non_tensor), "")
        return DualSegmentRollout(
            question=record.question,
            gold_answer=record.gold_answer,
            extra_fields=self._tool_extra_fields(
                non_tensor.get("tool_extra_fields")
            ),
        )

    def _tool_extra_fields(self, value: Any) -> Mapping[str, Any]:
        if isinstance(value, Mapping):
            return value
        if hasattr(value, "item") and not isinstance(value, (list, tuple)):
            try:
                candidate = value.item()
            except (TypeError, ValueError):
                return {}
            if isinstance(candidate, Mapping):
                return candidate
        if isinstance(value, (list, tuple)) and value:
            first = value[0]
            if isinstance(first, Mapping):
                return first
        return {}


class DualSegmentRowConverter:
    """Convert recorded dual-segment rollouts into solve and scoring rows."""

    def __init__(
        self,
        tokenizer: Any,
        builder: SegmentTrainingRowBuilder | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.builder = builder or SegmentTrainingRowBuilder()

    def convert(
        self, rollouts: Sequence[DualSegmentRollout]
    ) -> SegmentTrainingBatch:
        samples = [self._sample(rollout) for rollout in rollouts]
        return self.builder.build(samples)

    def _sample(self, rollout: DualSegmentRollout) -> SegmentSampleInput:
        extra = rollout.extra_fields
        solve_payload = extra.get("solve_trajectory")
        if not isinstance(solve_payload, Mapping):
            raise ValueError(
                "the rollout has no solve_trajectory in extra_fields; "
                "rubric-rlcr-st rows require the synchronous dual-segment loop"
            )
        solve = SegmentTrajectory.from_dict(solve_payload)
        scoring_payload = extra.get("scoring_trajectory")
        scoring = None
        scoring_text = None
        if isinstance(scoring_payload, Mapping):
            scoring = SegmentTrajectory.from_dict(scoring_payload)
            raw_text = extra.get("scoring_text")
            scoring_text = None if raw_text is None else str(raw_text)
        solve_text = self.tokenizer.decode(
            solve.response_ids, skip_special_tokens=True
        )
        return SegmentSampleInput(
            solve=solve,
            scoring=scoring,
            question=rollout.question,
            solve_text=solve_text,
            scoring_text=scoring_text,
            gold_answer=rollout.gold_answer,
        )


@dataclass(frozen=True)
class ExpandedSegmentBatch:
    """The two-row-per-rollout batch with its advantage telemetry."""

    batch: dict[str, Any]
    non_tensor_batch: dict[str, list[Any]]
    telemetry: tuple[SegmentGroupTelemetry, ...]
    missing_pairs: tuple[str, ...]
    rows: tuple[SegmentTrainingRow, ...] = ()


@dataclass(frozen=True)
class ExpandedSegmentEntry:
    """One expanded row and the input batch row it came from."""

    source_index: int
    row: SegmentTrainingRow


class DualSegmentBatchExpander:
    """Expand each rollout row into one solve row and one scoring row."""

    SUPPORTED_TENSORS = ("prompts", "responses", "attention_mask")

    def __init__(
        self,
        tokenizer: Any,
        converter: DualSegmentRowConverter | None = None,
        estimator: GrpoAdvantageEstimator | None = None,
        reader: DualSegmentRolloutReader | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.converter = converter or DualSegmentRowConverter(tokenizer)
        self.estimator = estimator or GrpoAdvantageEstimator()
        self.reader = reader or DualSegmentRolloutReader()

    def expand(self, data: Any) -> ExpandedSegmentBatch:
        """Split a rollout batch into solve and scoring training rows."""
        count = len(data)
        rollouts = [self.reader.read(data[index]) for index in range(count)]
        batches = [
            self.converter.convert([rollout]) for rollout in rollouts
        ]
        built: list[SegmentTrainingRow] = []
        missing: list[str] = []
        for batch in batches:
            missing.extend(batch.missing_pairs)
            built.extend(batch.solve_rows)
            built.extend(batch.scoring_rows)
        result = self.estimator.compute(built)
        entries: list[ExpandedSegmentEntry] = []
        cursor = 0
        for source_index, batch in enumerate(batches):
            row_count = len(batch.solve_rows) + len(batch.scoring_rows)
            for _ in range(row_count):
                entries.append(
                    ExpandedSegmentEntry(
                        source_index=source_index, row=result.rows[cursor]
                    )
                )
                cursor += 1
        return ExpandedSegmentBatch(
            batch=self._assemble_tensors(data, entries),
            non_tensor_batch=self._assemble_non_tensor(data, entries),
            telemetry=result.groups,
            missing_pairs=tuple(missing),
            rows=tuple(entry.row for entry in entries),
        )

    def _assemble_tensors(
        self, data: Any, entries: Sequence[ExpandedSegmentEntry]
    ) -> dict[str, Any]:
        input_batch = data.batch
        unsupported = set(input_batch) - set(self.SUPPORTED_TENSORS)
        if unsupported:
            raise ValueError(
                "unsupported batch tensors for dual-segment expansion: "
                f"{sorted(unsupported)}"
            )
        prompts = input_batch["prompts"]
        attention = input_batch["attention_mask"]
        prompt_length = prompts.shape[-1]
        template = prompts
        prompt_width = prompt_length
        response_width = 0
        prepared = []
        for entry in entries:
            row = entry.row
            if row.segment_type is SegmentType.SOLVE:
                prompt_row = prompts[entry.source_index]
                prompt_mask = attention[entry.source_index, :prompt_length]
                prompt_len = prompt_length
            else:
                prompt_row = self._row_tensor(template, row.prompt_ids)
                prompt_mask = self._row_tensor(
                    template, [1] * len(row.prompt_ids)
                )
                prompt_len = len(row.prompt_ids)
            response_row = self._row_tensor(template, row.response_ids)
            loss_mask = self._row_tensor(template, row.loss_mask)
            prompt_width = max(prompt_width, prompt_len)
            response_width = max(response_width, len(row.response_ids))
            prepared.append(
                (
                    prompt_row,
                    prompt_mask,
                    prompt_len,
                    response_row,
                    loss_mask,
                    len(row.response_ids),
                )
            )
        prompts_target = template.new_zeros((len(entries), prompt_width))
        responses_target = template.new_zeros((len(entries), response_width))
        attention_target = template.new_zeros(
            (len(entries), prompt_width + response_width)
        )
        for index, (
            prompt_row,
            prompt_mask,
            prompt_len,
            response_row,
            loss_mask,
            response_len,
        ) in enumerate(prepared):
            offset = prompt_width - prompt_len
            prompts_target[index, offset:prompt_width] = prompt_row
            attention_target[index, offset:prompt_width] = prompt_mask
            responses_target[index, :response_len] = response_row
            attention_target[
                index, prompt_width : prompt_width + response_len
            ] = loss_mask
        return {
            "prompts": prompts_target,
            "responses": responses_target,
            "attention_mask": attention_target,
        }

    def _row_tensor(self, template: Any, values: Sequence[int]) -> Any:
        values = [int(value) for value in values]
        if type(template).__module__.startswith("torch"):
            torch = importlib.import_module("torch")
            return torch.tensor(
                values, dtype=template.dtype, device=template.device
            )
        row = template.new_zeros((len(values),))
        for index, value in enumerate(values):
            row[index] = value
        return row

    def _assemble_non_tensor(
        self, data: Any, entries: Sequence[ExpandedSegmentEntry]
    ) -> dict[str, list[Any]]:
        source = data.non_tensor_batch
        keys = list(source.keys())
        for key in (
            "uid",
            "segment_type",
            "question_group",
            "source_rollout_id",
            "segment_fields",
        ):
            if key not in keys:
                keys.append(key)
        expanded: dict[str, list[Any]] = {key: [] for key in keys}
        for entry in entries:
            row = entry.row
            overrides = {
                "uid": row.uid,
                "segment_type": row.segment_type.value,
                "question_group": row.question_group,
                "source_rollout_id": row.source_rollout_id,
                "segment_fields": self._segment_fields(row),
            }
            for key in keys:
                if key in overrides:
                    expanded[key].append(overrides[key])
                else:
                    expanded[key].append(source[key][entry.source_index])
        return expanded

    def _segment_fields(self, row: SegmentTrainingRow) -> dict[str, Any]:
        failure = row.diagnostics.failure_reason
        return {
            "segment_type": row.segment_type.value,
            "question_group": row.question_group,
            "source_rollout_id": row.source_rollout_id,
            "reward": row.reward,
            "advantage": row.diagnostics.advantage,
            "effective_tokens": row.effective_tokens,
            "outcome": row.diagnostics.outcome,
            "confidence": row.diagnostics.confidence,
            "parse_status": row.diagnostics.parse_status.value,
            "failure_reason": None if failure is None else failure.value,
            "truncated": row.diagnostics.truncated,
            "accepted": row.diagnostics.accepted,
            "old_logprobs": (
                None
                if row.trajectory.old_logprobs is None
                else list(row.trajectory.old_logprobs)
            ),
            "prompt_hash": row.trajectory.prompt_hash,
            "weight_step": row.trajectory.weight_step,
        }


@dataclass(frozen=True)
class RoutedSegmentReward:
    """The reward and audit facts routed to one expanded training row."""

    segment_type: SegmentType
    reward: float
    outcome: int
    confidence: float | None
    parse_status: ParseStatus
    failure_reason: ScoringGateFailure | None
    truncated: bool
    accepted: bool
    effective_tokens: int
    brier_term: float
    advantage: float | None = None


class DualSegmentRewardRouter:
    """Route one expanded row's reward by its segment type."""

    def __init__(
        self,
        tokenizer: Any,
        converter: DualSegmentRowConverter | None = None,
        reward_formula: RewardFormula | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.converter = converter or DualSegmentRowConverter(tokenizer)
        self.reward_formula = reward_formula or RewardFormula()

    def route(self, row: Any) -> RoutedSegmentReward:
        """Return the reward for the row's segment type."""
        fields = getattr(row, "segment_fields", None)
        raw_type = getattr(row, "segment_type", None)
        if raw_type is None and isinstance(fields, Mapping):
            raw_type = fields.get("segment_type")
        if not raw_type:
            raise ValueError(
                "rubric-rlcr-st reward routing requires segment_type on the "
                "expanded row"
            )
        segment_type = SegmentType(raw_type)
        if isinstance(fields, Mapping) and "reward" in fields:
            return self._from_fields(segment_type, fields)
        batch = self.converter.convert(
            [
                DualSegmentRollout(
                    question=row.question,
                    gold_answer=row.gold_answer,
                    extra_fields=row.tool_extra_fields or {},
                )
            ]
        )
        if segment_type is SegmentType.SOLVE:
            return self._from_row(batch.solve_rows[0])
        if not batch.scoring_rows:
            raise ValueError(
                "the rollout has no scoring row to route a scoring reward to: "
                f"{batch.missing_pairs!r}"
            )
        return self._from_row(batch.scoring_rows[0])

    def _from_fields(
        self, segment_type: SegmentType, fields: Mapping[str, Any]
    ) -> RoutedSegmentReward:
        failure = fields.get("failure_reason")
        confidence = fields.get("confidence")
        outcome = int(fields["outcome"])
        accepted = bool(fields.get("accepted", False))
        return RoutedSegmentReward(
            segment_type=segment_type,
            reward=float(fields["reward"]),
            outcome=outcome,
            confidence=None if confidence is None else float(confidence),
            parse_status=ParseStatus(fields["parse_status"]),
            failure_reason=(
                None if failure is None else ScoringGateFailure(failure)
            ),
            truncated=bool(fields.get("truncated", False)),
            accepted=accepted,
            effective_tokens=int(fields.get("effective_tokens", 0)),
            brier_term=self._brier_term(outcome, confidence, accepted),
            advantage=(
                None
                if fields.get("advantage") is None
                else float(fields["advantage"])
            ),
        )

    def _from_row(self, row: SegmentTrainingRow) -> RoutedSegmentReward:
        diagnostics = row.diagnostics
        return RoutedSegmentReward(
            segment_type=row.segment_type,
            reward=row.reward,
            outcome=diagnostics.outcome,
            confidence=diagnostics.confidence,
            parse_status=diagnostics.parse_status,
            failure_reason=diagnostics.failure_reason,
            truncated=diagnostics.truncated,
            accepted=diagnostics.accepted,
            effective_tokens=row.effective_tokens,
            brier_term=self._brier_term(
                diagnostics.outcome,
                diagnostics.confidence,
                diagnostics.accepted,
            ),
            advantage=diagnostics.advantage,
        )

    def _brier_term(
        self, outcome: int, confidence: float | None, accepted: bool
    ) -> float:
        if not accepted or confidence is None:
            return 0.0
        return self.reward_formula.brier_term(outcome, confidence)
