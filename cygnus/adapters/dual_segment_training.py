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
import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.health import HealthAgentLoopManager, HealthAwaitableRunner
from cygnus.adapters.rubric_agent_loop import AgentLoopRolloutRecordFactory
from cygnus.adapters.segment_loss_update import SegmentLossUpdateSeam
from cygnus.reward.model import ParseStatus
from cygnus.reward.reflective import ScoringGateFailure
from cygnus.reward.formula import RewardFormula
from cygnus.reward.scoring_arm import SegmentTrajectory, SegmentType
from cygnus.reward.segment_training import (
    GrpoAdvantageEstimator,
    SegmentGroupTelemetry,
    SegmentSampleInput,
    SegmentTrainingBatch,
    SegmentTrainingRow,
    SegmentTrainingRowBuilder,
)

LOGGER = logging.getLogger("cygnus.dual_segment")


@dataclass(frozen=True)
class DualSegmentRollout:
    """One rollout's question, gold answer, and recorded segment fields."""

    question: str
    gold_answer: str
    extra_fields: Mapping[str, Any]


class DualSegmentRolloutReader:
    """Reads a DataProto row's question, gold answer, and extra fields."""

    SCALAR_KEYS = frozenset(
        {
            "uid",
            "session_id",
            "global_steps",
            "index",
            "extra_info",
            "reward_model",
            "tool_extra_fields",
        }
    )

    def __init__(
        self, records: AgentLoopRolloutRecordFactory | None = None
    ) -> None:
        self.records = records or AgentLoopRolloutRecordFactory()

    def read(self, item: Any) -> DualSegmentRollout:
        non_tensor = item.non_tensor_batch
        values = {
            key: self._row_value(key, value)
            for key, value in non_tensor.items()
        }
        record = self.records.create(values, "")
        return DualSegmentRollout(
            question=record.question,
            gold_answer=record.gold_answer,
            extra_fields=self._tool_extra_fields(
                values.get("tool_extra_fields")
            ),
        )

    def _row_value(self, key: str, value: Any) -> Any:
        """Unwrap a one-row DataProto field to its scalar value."""
        if value is None:
            return None
        if hasattr(value, "item") and not isinstance(
            value, (str, bytes, list, tuple, Mapping)
        ):
            try:
                return value.item()
            except (TypeError, ValueError):
                return value
        if key in self.SCALAR_KEYS and isinstance(value, (list, tuple)):
            if len(value) == 1:
                return value[0]
        return value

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
    """Expand each rollout row into one solve row and one scoring row.

    The expanded batch keeps the known verl tensors (``prompts``,
    ``responses``, ``attention_mask``, and ``loss_mask`` when present) and
    copies any other tensor key per source row, so an extra field such as
    ``loss_mask = response_mask`` never aborts the expansion. The batch
    container is duck-typed: a plain mapping or a TensorDict-shaped container
    both work, and the writer rebuilds the container type when it can.
    """

    KNOWN_TENSORS = (
        "prompts",
        "responses",
        "attention_mask",
        "response_mask",
        "loss_mask",
        "input_ids",
        "position_ids",
        "rollout_log_probs",
    )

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
        keys = self._batch_keys(input_batch)
        missing = [
            key for key in ("prompts", "attention_mask") if key not in keys
        ]
        if missing:
            raise ValueError(
                "the rollout batch is missing tensors required for "
                f"dual-segment expansion: {missing}"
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
        response_mask_target = input_batch.get(
            "response_mask", input_batch["responses"]
        ).new_zeros((len(entries), response_width))
        logprobs_template = input_batch.get("rollout_log_probs")
        logprobs_target = (
            None
            if logprobs_template is None
            else logprobs_template.new_zeros((len(entries), response_width))
        )
        for index, (
            prompt_row,
            prompt_mask,
            prompt_len,
            response_row,
            loss_mask,
            response_len,
        ) in enumerate(prepared):
            row = entries[index].row
            offset = prompt_width - prompt_len
            prompts_target[index, offset:prompt_width] = prompt_row
            attention_target[index, offset:prompt_width] = prompt_mask
            responses_target[index, :response_len] = response_row
            response_attention = self._row_tensor(
                template, [1] * response_len
            )
            attention_target[
                index, prompt_width : prompt_width + response_len
            ] = response_attention
            response_mask_target[index, :response_len] = loss_mask
            if logprobs_target is not None:
                old_logprobs = entries[index].row.old_logprobs
                if old_logprobs is None or len(old_logprobs) != response_len:
                    raise ValueError(
                        "each expanded segment must carry one old logprob per "
                        f"response token, got {None if old_logprobs is None else len(old_logprobs)} "
                        f"for {response_len} tokens"
                    )
                logprobs_target[index, :response_len] = self._row_tensor(
                    logprobs_template, old_logprobs
                )
        input_ids_target = template.new_zeros(
            (len(entries), prompt_width + response_width)
        )
        position_ids_target = template.new_zeros(
            (len(entries), prompt_width + response_width)
        )
        for index in range(len(entries)):
            input_ids_target[index, :prompt_width] = prompts_target[index]
            input_ids_target[index, prompt_width:] = responses_target[index]
            for position in range(prompt_width + response_width):
                position_ids_target[index, position] = (
                    position
                    if position < prompt_width + len(entries[index].row.response_ids)
                    else 0
                )
        assembled: dict[str, Any] = {
            "prompts": prompts_target,
            "responses": responses_target,
            "attention_mask": attention_target,
            "response_mask": response_mask_target,
            "loss_mask": response_mask_target,
            "input_ids": input_ids_target,
            "position_ids": position_ids_target,
        }
        if logprobs_target is not None:
            assembled["rollout_log_probs"] = logprobs_target
        for key in keys:
            if key in self.KNOWN_TENSORS:
                continue
            assembled[key] = self._duplicate_extra_tensor(
                input_batch[key], entries
            )
        return assembled

    def _batch_keys(self, input_batch: Any) -> list[str]:
        if hasattr(input_batch, "keys"):
            return list(input_batch.keys())
        return list(input_batch)

    def _duplicate_extra_tensor(
        self, value: Any, entries: Sequence[ExpandedSegmentEntry]
    ) -> Any:
        """Copy an extra tensor key per source row, one row per segment."""
        row_shape = tuple(getattr(value, "shape", ()))[1:]
        shape = (len(entries),) + row_shape
        if hasattr(value, "new_zeros"):
            target = value.new_zeros(shape)
        else:
            target = [None] * len(entries)
        for index, entry in enumerate(entries):
            target[index] = value[entry.source_index]
        return target

    def _row_tensor(self, template: Any, values: Sequence[Any]) -> Any:
        values = list(values)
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
        """Per-row audit fields without duplicating the old logprobs.

        The full old logprobs already live on the row's trajectory in
        ``tool_extra_fields`` and are read from ``SegmentTrainingRow`` by
        ``SegmentPolicySampleBuilder``. Copying them again into every
        expanded row's ``segment_fields`` doubled the per-step payload (two
        trajectories plus two logprob lists per rollout, about 1 GB of Python
        objects per step), so only the token count is recorded here.
        """
        failure = row.diagnostics.failure_reason
        old_logprobs = row.trajectory.old_logprobs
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
            "old_logprobs_tokens": (
                0 if old_logprobs is None else len(old_logprobs)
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

    @check(
        Lean(project="cygnus", module="Frontier.Layers.Protocol", theorem="Frontier.rewardOf_true"),
        relation=Relation(
            id="confidence.router_brier",
            property="Supplies the unweighted Brier term of the valid reward.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], accepted and present"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/adapters/test_dual_segment_training.py::TestDualSegmentTraining::test_reward_manager_routes_solve_and_scoring_rows_to_their_rewards",
                "tests/adapters/test_dual_segment_training.py::TestDualSegmentTraining::test_invalid_scoring_row_routes_to_zero_reward_and_zero_loss_mask",
            ),
        ),
    )
    def _brier_term(
        self, outcome: int, confidence: float | None, accepted: bool
    ) -> float:
        if not accepted or confidence is None:
            return 0.0
        return self.reward_formula.brier_term(outcome, confidence)


class VerlTokenizerFactory:
    """Loads the tokenizer named by a verl config, lazily importing transformers."""

    def create(self, verl_config: Any) -> Any:
        model = getattr(verl_config, "actor_rollout_ref", None)
        model = getattr(model, "model", None) if model is not None else None
        path = self._value(model, "tokenizer_path") or self._value(
            model, "path"
        )
        transformers = importlib.import_module("transformers")
        return transformers.AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=bool(
                self._value(model, "trust_remote_code", False)
            ),
        )

    def _value(self, model: Any, key: str, default: Any = None) -> Any:
        if model is None:
            return default
        if hasattr(model, "get"):
            return model.get(key, default)
        return getattr(model, key, default)


@dataclass
class ExpandedSegmentDataProto:
    """DataProto-compatible view over one expanded segment row."""

    batch: dict[str, Any]
    non_tensor_batch: dict[str, Any]
    length: int

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> ExpandedSegmentDataProto:
        if index != 0 or self.length != 1:
            raise IndexError("an expanded TQ reward row contains exactly one segment")
        return ExpandedSegmentDataProto(
            batch={key: value[0] for key, value in self.batch.items()},
            non_tensor_batch={
                key: value[0] for key, value in self.non_tensor_batch.items()
            },
            length=1,
        )


class ExpandedBatchWriter:
    """Writes the expanded rows back into the rollout batch in place.

    The batch container is duck-typed: a plain mapping is updated per key, and
    a TensorDict-shaped container is rebuilt with the expanded batch size so
    the doubled row count stays consistent.
    """

    @staticmethod
    def single_row(expanded: ExpandedSegmentBatch, index: int) -> ExpandedSegmentDataProto:
        """Expose one expanded row through the existing reward-manager seam."""
        return ExpandedSegmentDataProto(
            batch={
                key: value[index : index + 1]
                for key, value in expanded.batch.items()
            },
            non_tensor_batch={
                key: [values[index]]
                for key, values in expanded.non_tensor_batch.items()
            },
            length=1,
        )

    def write(self, data: Any, expanded: ExpandedSegmentBatch) -> None:
        count = self._row_count(expanded)
        batch = getattr(data, "batch", None)
        if batch is not None:
            data.batch = self._batch(batch, expanded.batch, count)
        non_tensor = getattr(data, "non_tensor_batch", None)
        if non_tensor is not None:
            for key, values in expanded.non_tensor_batch.items():
                non_tensor[key] = self._values(
                    key, non_tensor.get(key), values
                )

    def _values(
        self, key: str, original: Any, values: Sequence[Any]
    ) -> Any:
        """Write a non-tensor field as an array without truncating strings.

        A fixed-width unicode column (numpy's default string array) would
        silently truncate the longer expanded uids such as
        ``group-1:scoring`` back to the source width, merging solve and
        scoring rows into one GRPO group. String columns therefore become
        object arrays, and the written values are verified against the
        expanded values. New keys (``segment_type``, ``question_group``,
        ``source_rollout_id``, ``segment_fields``) are written as object
        arrays to satisfy DataProto's ndarray contract; when numpy is not
        installed the plain list is kept for framework-free fakes.
        """
        if original is not None and hasattr(original, "dtype"):
            module = importlib.import_module(
                type(original).__module__.split(".", 1)[0]
            )
            if self._dtype(original) is object and hasattr(module, "empty"):
                array = module.empty(len(values), dtype=object)
                array[:] = values
            else:
                array = module.array(values, dtype=self._dtype(original))
            self._verify(key, values, array)
            return array
        array = self._object_array(values)
        if array is None:
            return values
        self._verify(key, values, array)
        return array

    def _dtype(self, original: Any) -> Any:
        if getattr(original.dtype, "kind", None) in ("U", "S"):
            return object
        return original.dtype

    def _object_array(self, values: Sequence[Any]) -> Any:
        try:
            numpy = importlib.import_module("numpy")
        except ModuleNotFoundError:
            return None
        if not hasattr(numpy, "empty"):
            return numpy.array(values, dtype=object)
        array = numpy.empty(len(values), dtype=object)
        array[:] = values
        return array

    def _verify(
        self, key: str, values: Sequence[Any], array: Any
    ) -> None:
        if len(array) != len(values) or any(
            actual != expected for actual, expected in zip(array, values)
        ):
            raise ValueError(
                f"expanded non-tensor field {key!r} was truncated or altered "
                "when written back to the batch"
            )

    def _row_count(self, expanded: ExpandedSegmentBatch) -> int:
        if expanded.non_tensor_batch:
            return len(next(iter(expanded.non_tensor_batch.values())))
        return len(expanded.rows)

    def _batch(self, batch: Any, tensors: Mapping[str, Any], count: int) -> Any:
        if hasattr(batch, "batch_size") and type(batch).__module__.startswith(
            "tensordict"
        ):
            try:
                return type(batch)(dict(tensors), batch_size=[count])
            except (TypeError, ValueError):
                LOGGER.warning(
                    "could not rebuild the TensorDict with %s rows; "
                    "updating fields in place",
                    count,
                )
        for key, value in tensors.items():
            batch[key] = value
        return batch


class DualSegmentAgentLoopManager:
    """Proxy around verl's AgentLoopManagerTQ that expands dual-segment rows.

    It composes the health proxy so the scheduled health check still runs on
    the solve batch unchanged. After generation, each rollout row is expanded
    into one solve row and one scoring row with their own uid, prompt,
    response, mask, old logprob, and segment fields, so the reward manager and
    GRPO grouping see two independent training rows per rollout.
    """

    def __init__(
        self,
        inner: Any,
        expander: DualSegmentBatchExpander,
        writer: ExpandedBatchWriter | None = None,
        update_seam: Any = None,
        logger: Any = LOGGER,
        expand_on_dispatch: bool = True,
    ) -> None:
        self.inner = inner
        self.expander = expander
        self.writer = writer or ExpandedBatchWriter()
        self.update_seam = update_seam
        self.logger = logger
        self.expand_on_dispatch = expand_on_dispatch

    @classmethod
    def create(cls, *args: Any, **kwargs: Any) -> DualSegmentAgentLoopManager:
        """Build the proxy; verl calls this classmethod from main_ppo."""
        inner = HealthAgentLoopManager.create(
            *args,
            manager_class=cls._verl_manager_class(),
            **kwargs,
        )
        tokenizer = VerlTokenizerFactory().create(kwargs.get("config"))
        return cls(
            inner=inner,
            expander=DualSegmentBatchExpander(tokenizer),
            writer=ExpandedBatchWriter(),
            update_seam=SegmentLossUpdateSeam.from_environment(os.environ),
            logger=LOGGER,
            expand_on_dispatch=False,
        )

    @staticmethod
    def _verl_manager_class() -> Any:
        module = importlib.import_module("verl.trainer.ppo.v1.agent_loop_tq")
        return getattr(module, "AgentLoopManagerTQ")

    def generate_sequences(self, prompts: Any) -> None:
        """Delegate generation, then expand the batch into solve/scoring rows."""
        self.inner.generate_sequences(prompts)
        if not self.expand_on_dispatch:
            return
        expanded = self.expander.expand(prompts)
        self.writer.write(prompts, expanded)
        if self.update_seam is not None:
            self.update_seam.record_expanded_batch(expanded)


@dataclass(frozen=True)
class ScoredSegmentOutput:
    """One scored AgentLoop trajectory ready for TransferQueue storage."""

    GENERATION_STEP_FIELDS = (
        "global_steps", "min_global_steps", "max_global_steps"
    )

    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float]
    reward_score: float
    segment_type: SegmentType
    extra_fields: dict[str, Any]


class DualSegmentAgentLoopWorker:
    """Expand and score one completed TQ rollout before it is stored."""

    @classmethod
    def from_verl(cls, worker: Any) -> DualSegmentAgentLoopWorker:
        """Build the runtime adapter from verl's worker dependencies."""
        reward_module = importlib.import_module("cygnus.adapters.verl_reward")
        return cls(
            expander=DualSegmentBatchExpander(worker.tokenizer),
            reward_manager=reward_module.VerlRewardManager(
                config=worker.config,
                tokenizer=worker.tokenizer,
            ),
            writer=DualSegmentTransferQueueWriter(),
        )

    def __init__(
        self,
        expander: DualSegmentBatchExpander,
        reward_manager: Any,
        awaitable_runner: HealthAwaitableRunner | None = None,
        writer: DualSegmentTransferQueueWriter | None = None,
        protocol_module: Any = None,
    ) -> None:
        self.expander = expander
        self.reward_manager = reward_manager
        self.awaitable_runner = awaitable_runner or HealthAwaitableRunner()
        self.writer = writer or DualSegmentTransferQueueWriter()
        self.protocol_module = protocol_module

    async def postprocess(self, output: Any, kwargs: Mapping[str, Any], validate: bool) -> Any:
        """Expand one real AgentLoopOutput and store both scored segments."""
        data = self._rollout_data(output, kwargs)
        outputs = self.expand_completed_rollout(data)
        steps = self._generation_steps(output.extra_fields)
        raw_prompt = output.extra_fields.get("raw_prompt") or kwargs.get("raw_prompt")
        extra_info = kwargs.get("extra_info") or {}
        reward_model = kwargs.get("reward_model") or {}
        question = extra_info.get("question")
        gold_answer = reward_model.get("ground_truth")
        if not question or gold_answer is None or not raw_prompt:
            raise ValueError(
                "ST saved segments require the dataloader question, gold "
                "answer and raw prompt for paired-confidence reuse"
            )
        outputs = [
            ScoredSegmentOutput(
                prompt_ids=item.prompt_ids,
                response_ids=item.response_ids,
                response_mask=item.response_mask,
                response_logprobs=item.response_logprobs,
                reward_score=item.reward_score,
                segment_type=item.segment_type,
                extra_fields={
                    **steps,
                    **item.extra_fields,
                    "question": str(question),
                    "gold_answer": str(gold_answer),
                    "raw_prompt": raw_prompt,
                },
            )
            for item in outputs
        ]
        return await self.writer.write(outputs, kwargs, validate)

    def _rollout_data(self, output: Any, kwargs: Mapping[str, Any]) -> Any:
        torch = importlib.import_module("torch")
        tensordict = importlib.import_module("tensordict")
        protocol = self.protocol_module or importlib.import_module("verl.protocol")
        prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
        responses = torch.tensor(output.response_ids, dtype=torch.int64)
        response_mask = torch.tensor(output.response_mask, dtype=torch.int64)
        input_ids = torch.cat([prompts, responses], dim=0)
        fields = {
            "prompts": prompts.unsqueeze(0),
            "responses": responses.unsqueeze(0),
            "response_mask": response_mask.unsqueeze(0),
            "attention_mask": torch.ones_like(input_ids).unsqueeze(0),
            "input_ids": input_ids.unsqueeze(0),
            "position_ids": torch.arange(input_ids.shape[0]).unsqueeze(0),
        }
        if output.response_logprobs is not None:
            fields["rollout_log_probs"] = torch.tensor(
                output.response_logprobs, dtype=torch.float32
            ).unsqueeze(0)
        numpy = importlib.import_module("numpy")
        non_tensor = {
            key: self._non_tensor_row(numpy, value)
            for key, value in kwargs.items()
        }
        non_tensor["tool_extra_fields"] = self._non_tensor_row(
            numpy, dict(output.extra_fields)
        )
        return protocol.DataProto(
            batch=tensordict.TensorDict(fields, batch_size=[1]),
            non_tensor_batch=non_tensor,
        )

    @staticmethod
    def _non_tensor_row(numpy: Any, value: Any) -> Any:
        """Keep one scalar or nested message value in a shape-(1,) row."""
        row = numpy.empty(1, dtype=object)
        row[0] = value
        return row

    def expand_completed_rollout(self, data: Any) -> list[ScoredSegmentOutput]:
        """Return separately rewarded solve and scoring AgentLoop outputs."""
        if len(data) != 1:
            raise ValueError("TQ segment expansion requires exactly one completed rollout")
        expanded = self.expander.expand(data)
        if expanded.missing_pairs:
            raise ValueError(
                "rubric-rlcr-st cannot train an outcome-only solve row from a "
                "missing scoring pair: "
                f"{list(expanded.missing_pairs)!r}"
            )
        if len(expanded.rows) != 2:
            raise ValueError(
                "a completed ST rollout must contain exactly one solve and "
                f"one scoring row, got {len(expanded.rows)}"
            )
        return [
            self._score(expanded, index)
            for index in range(len(expanded.rows))
        ]

    def _score(self, expanded: ExpandedSegmentBatch, index: int) -> ScoredSegmentOutput:
        row = expanded.rows[index]
        result = self.awaitable_runner.resolve(
            self.reward_manager.run_single(
                ExpandedBatchWriter.single_row(expanded, index)
            )
        )
        if not row.response_ids:
            raise ValueError("a segment with no response tokens cannot enter GRPO")
        if row.old_logprobs is None:
            raise ValueError("a scored segment requires its own old logprobs")
        return ScoredSegmentOutput(
            prompt_ids=list(row.prompt_ids),
            response_ids=list(row.response_ids),
            response_mask=list(row.loss_mask),
            response_logprobs=list(row.old_logprobs),
            reward_score=float(result["reward_score"]),
            segment_type=row.segment_type,
            extra_fields={
                "reward_extra_info": result["reward_extra_info"],
                "segment_fields": expanded.non_tensor_batch["segment_fields"][index],
                "scoring_arm": "rubric-rlcr-st",
            },
        )

    @staticmethod
    def _generation_steps(source: Mapping[str, Any]) -> dict[str, int]:
        """Keep the rollout server's version metadata beside each segment."""
        steps = {
            key: source[key]
            for key in ScoredSegmentOutput.GENERATION_STEP_FIELDS
            if source.get(key) is not None
        }
        if "global_steps" not in steps:
            raise ValueError(
                "ST rollout output has no behavior-policy generation steps"
            )
        # LLMServerClient sets both bounds to the server-reported global step
        # when a synchronous generation has no partial-rollout span.
        for key in ("min_global_steps", "max_global_steps"):
            if key not in steps:
                steps[key] = steps["global_steps"]
        return {key: int(value) for key, value in steps.items()}


class DualSegmentTransferQueueWriter:
    """Store independently keyed solve/scoring trajectories in verl TQ."""

    def __init__(
        self,
        tensordict_module: Any = None,
        queue: Any = None,
    ) -> None:
        self.tensordict_module = tensordict_module
        self.queue = queue

    def write(self, outputs: Sequence[ScoredSegmentOutput], kwargs: Mapping[str, Any], validate: bool) -> Any:
        """Build the same fields as verl's worker, with per-segment GRPO uids."""
        if not outputs:
            raise ValueError("a completed rollout produced no segment rows")
        torch = importlib.import_module("torch")
        tq = self.queue or importlib.import_module("transfer_queue")
        td_utils = self.tensordict_module or importlib.import_module(
            "verl.utils.tensordict_utils"
        )
        fields, keys, tags = [], [], []
        for output in outputs:
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            response_mask = torch.tensor(output.response_mask, dtype=torch.int64)
            field = {
                "prompts": prompts,
                "responses": responses,
                "response_mask": response_mask,
                "loss_mask": response_mask,
                "rollout_log_probs": torch.tensor(
                    output.response_logprobs, dtype=torch.float32
                ),
                "input_ids": torch.cat([prompts, responses], dim=0),
                "position_ids": torch.arange(
                    len(output.prompt_ids) + len(output.response_ids),
                    dtype=torch.int64,
                ),
                "attention_mask": torch.cat(
                    [torch.ones_like(prompts), torch.ones_like(responses)]
                ),
                "extra_fields": dict(output.extra_fields),
                "uid": f"{kwargs['uid']}:{output.segment_type.value}",
                "segment_type": output.segment_type.value,
                "num_turns": 1,
            }
            for key, value in kwargs.items():
                if key != "uid":
                    field[key] = value
            # ReplayBuffer selects trajectories by the raw prompt uid before
            # the first underscore. The independent segment session lives in
            # the key's middle component, not in its final output index:
            # verl computes GRPO from each session's greatest index only.
            key = (
                f"{kwargs['uid']}_{output.segment_type.value}_"
                f"{kwargs['session_id']}_0"
            )
            rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
            rm_scores[-1] = output.reward_score
            field["rm_scores"] = rm_scores
            keys.append(key)
            fields.append(field)
            generation_steps = {
                key: field["extra_fields"].get(key)
                for key in ScoredSegmentOutput.GENERATION_STEP_FIELDS
            }
            missing = [
                key for key, value in generation_steps.items() if value is None
            ]
            if missing:
                raise ValueError(
                    "ST TQ tags require the rollout generation steps; missing "
                    f"{missing!r}"
                )
            tags.append(
                {
                    "status": "success",
                    "prompt_len": len(output.prompt_ids),
                    "response_len": len(output.response_ids),
                    "seq_len": len(output.prompt_ids) + len(output.response_ids),
                    "global_steps": int(kwargs["global_steps"]),
                    "min_global_steps": generation_steps["min_global_steps"],
                    "max_global_steps": generation_steps["max_global_steps"],
                }
            )
        batch = td_utils.list_of_dict_to_tensordict(fields)
        return tq.async_kv_batch_put(
            keys=keys,
            fields=batch,
            tags=tags,
            partition_id="val" if validate else "train",
        )
