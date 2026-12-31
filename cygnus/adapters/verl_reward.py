"""verl reward-loop manager backed by the Cygnus reward entry.

This module is loaded by verl through ``reward.reward_manager.source=importlib``.
It maps one DataProto row to a kernel ``RolloutRecord``, calls
``RewardEntry.score_batch`` and returns the scalar reward plus audit fields.

For the scoring-segment confidence source, verl calls this manager once per
rollout (``data[i : i + 1]``). The kernel's imputation rule needs the whole
group, so ``GroupScoreCoordinator`` buffers rows by ``uid`` and flushes when
``rollout.n`` members have arrived. ``reward.num_workers`` must be 1 so every
member of a group reaches the same buffering process.

The module must stay importable on a development machine: it does not import
torch or verl. Tensors are handled through their public duck-typed interface,
and the tests use ``FakeTensor`` doubles.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.dual_segment_training import (
    DualSegmentRewardRouter,
    RoutedSegmentReward,
)
from cygnus.adapters.reward_entry import AbsentScorer, RewardEntryFactory, RecordedReplayPolicy
from cygnus.reward.entry import RolloutReward, RewardEntry
from cygnus.reward.model import ConfidenceSource, ParseStatus, RolloutRecord
from cygnus.reward.recorded import (
    RecordedBatchScoring,
    RecordedScorer,
    RolloutScoreRecording,
)
from cygnus.reward.scoring_arm import (
    ARM_NAME,
    ScoringTrainingConfig,
    SegmentType,
)


class OverlongPenalty:
    """DAPO's linear penalty for responses that approach the length limit.

    The formula matches the server's verl 0.9.0
    ``verl/workers/reward_manager/dapo.py``::

        expected_len = max_resp_len - buffer_len
        exceed_len = response_length - expected_len
        penalty = min(-exceed_len / buffer_len * penalty_factor, 0)

    The rubric-rlcr manager replaces verl's DAPO reward manager, so it reads
    the same ``reward.reward_kwargs`` keys and applies the same adjustment.
    A missing or disabled configuration leaves every reward unchanged.
    """

    def __init__(
        self,
        enabled: bool = False,
        buffer_len: int = 0,
        penalty_factor: float = 0.0,
        max_resp_len: int = 0,
        log: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.buffer_len = int(buffer_len)
        self.penalty_factor = float(penalty_factor)
        self.max_resp_len = int(max_resp_len)
        self.log = bool(log)
        if self.enabled:
            if self.max_resp_len <= 0:
                raise ValueError(
                    "max_resp_len must be positive when the overlong "
                    "penalty is enabled"
                )
            if self.buffer_len <= 0:
                raise ValueError(
                    "overlong_buffer.len must be positive when the "
                    "overlong penalty is enabled"
                )
            if self.max_resp_len < self.buffer_len:
                raise ValueError(
                    "max_resp_len must be larger than overlong_buffer.len"
                )

    @classmethod
    def from_config(cls, config: Any) -> OverlongPenalty:
        """Read verl's ``reward.reward_kwargs`` DAPO keys."""
        if config is None or not hasattr(config, "get"):
            return cls()
        reward = config.get("reward")
        if reward is None:
            return cls()
        kwargs = reward.get("reward_kwargs")
        if kwargs is None:
            return cls()
        buffer_cfg = kwargs.get("overlong_buffer_cfg")
        if buffer_cfg is None:
            return cls()
        max_resp_len = kwargs.get("max_resp_len")
        if max_resp_len is None:
            data = config.get("data")
            max_resp_len = (
                data.get("max_response_length") if data is not None else None
            )
        return cls(
            enabled=bool(buffer_cfg.get("enable", False)),
            buffer_len=int(buffer_cfg.get("len") or 0),
            penalty_factor=float(buffer_cfg.get("penalty_factor") or 0.0),
            max_resp_len=int(max_resp_len or 0),
            log=bool(buffer_cfg.get("log", False)),
        )

    def adjust(self, response_length: int) -> float:
        """Return the non-positive reward adjustment for one response."""
        if not self.enabled:
            return 0.0
        expected_len = self.max_resp_len - self.buffer_len
        exceed_len = int(response_length) - expected_len
        return min(
            -exceed_len / self.buffer_len * self.penalty_factor, 0.0
        )


class RolloutRowIdentity:
    """Stable identity of one verl rollout row."""

    def __init__(
        self,
        rollout_id: str,
        group_id: str,
        index: int,
        session_id: int | None,
    ) -> None:
        self.rollout_id = rollout_id
        self.group_id = group_id
        self.index = index
        self.session_id = session_id


class SegmentRowFields(NamedTuple):
    """The rubric-rlcr-st segment facts carried by one expanded row."""

    tool_extra_fields: Mapping[str, Any]
    segment_type: SegmentType | None = None
    fields: Mapping[str, Any] | None = None


class VerlRolloutRow:
    """Decoded text and metadata for one verl batch row."""

    def __init__(
        self,
        rollout_id: str,
        solve_segment: str,
        question: str,
        gold_answer: str,
        group_id: str,
        index: int,
        session_id: int | None,
        global_steps: int | None,
        recording: RolloutScoreRecording,
        response_length: int = 0,
        tool_extra_fields: Mapping[str, Any] | None = None,
        segment_type: SegmentType | str | None = None,
        segment_fields: Mapping[str, Any] | None = None,
    ) -> None:
        self.identity = RolloutRowIdentity(
            rollout_id=rollout_id,
            group_id=group_id,
            index=index,
            session_id=session_id,
        )
        self.solve_segment = solve_segment
        self.question = question
        self.gold_answer = gold_answer
        self.global_steps = global_steps
        self.recording = recording
        self.response_length = int(response_length)
        self.segment = SegmentRowFields(
            tool_extra_fields=(
                {} if tool_extra_fields is None else tool_extra_fields
            ),
            segment_type=(
                None
                if segment_type is None
                else SegmentType(segment_type)
            ),
            fields=segment_fields,
        )

    @property
    def rollout_id(self) -> str:
        return self.identity.rollout_id

    @property
    def group_id(self) -> str:
        return self.identity.group_id

    @property
    def index(self) -> int:
        return self.identity.index

    @property
    def session_id(self) -> int | None:
        return self.identity.session_id

    @property
    def tool_extra_fields(self) -> Mapping[str, Any]:
        return self.segment.tool_extra_fields

    @property
    def segment_type(self) -> SegmentType | None:
        return self.segment.segment_type

    @property
    def segment_fields(self) -> Mapping[str, Any] | None:
        return self.segment.fields

    def record(self) -> RolloutRecord:
        return RolloutRecord(
            rollout_id=self.rollout_id,
            group_id=self.group_id,
            question=self.question,
            solve_segment=self.solve_segment,
            gold_answer=self.gold_answer,
        )


class VerlRolloutReader:
    """Maps DataProto-shaped rows to kernel ``RolloutRecord`` objects."""

    PROBLEM_MARKER = "PROBLEM:"

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def records(self, data: Any) -> list[RolloutRecord]:
        return [
            self.row(data[index], index).record()
            for index in range(len(data))
        ]

    def row(self, item: Any, index: int) -> VerlRolloutRow:
        prompt_ids = item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]
        valid_prompt_length = int(
            item.batch["attention_mask"][:prompt_length].sum()
        )
        valid_prompt_ids = (
            prompt_ids[-valid_prompt_length:]
            if valid_prompt_length > 0
            else prompt_ids[:0]
        )
        response_ids = item.batch["responses"]
        valid_response_length = int(
            item.batch["attention_mask"][prompt_length:].sum()
        )
        valid_response_ids = response_ids[:valid_response_length]

        prompt_text = self._decode(valid_prompt_ids)
        solve_segment = self._decode(valid_response_ids)
        group_id = self._group_id(item, index)
        session_id = self._session_id(item)
        return VerlRolloutRow(
            rollout_id=f"{group_id}:{session_id if session_id is not None else index}",
            solve_segment=solve_segment,
            question=self._question(item, prompt_text),
            gold_answer=self._gold_answer(item),
            group_id=group_id,
            index=index,
            session_id=session_id,
            global_steps=self._global_steps(item),
            recording=self._recording(item),
            response_length=valid_response_length,
            tool_extra_fields=self._tool_extra_fields(item),
            segment_type=self._segment_type(item),
            segment_fields=self._segment_fields(item),
        )

    def _decode(self, token_ids: Any) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def _question(self, item: Any, prompt_text: str) -> str:
        raw_prompt = item.non_tensor_batch.get("raw_prompt")
        if raw_prompt is not None:
            for message in raw_prompt:
                if message.get("role") == "user":
                    return self._strip_problem(str(message.get("content", "")))
        extra_info = item.non_tensor_batch.get("extra_info") or {}
        if isinstance(extra_info, Mapping) and extra_info.get("question"):
            return str(extra_info["question"])
        return self._strip_problem(prompt_text)

    def _strip_problem(self, content: str) -> str:
        if self.PROBLEM_MARKER in content:
            content = content.split(self.PROBLEM_MARKER, 1)[1]
        return content.strip()

    def _gold_answer(self, item: Any) -> str:
        reward_model = item.non_tensor_batch.get("reward_model")
        if isinstance(reward_model, Mapping):
            return str(reward_model.get("ground_truth", ""))
        return "" if reward_model is None else str(reward_model)

    def _group_id(self, item: Any, index: int) -> str:
        uid = item.non_tensor_batch.get("uid")
        if uid is not None:
            return str(uid)
        extra_info = item.non_tensor_batch.get("extra_info") or {}
        if isinstance(extra_info, Mapping) and "index" in extra_info:
            return f"index-{extra_info['index']}"
        return f"index-{index}"

    def _session_id(self, item: Any) -> int | None:
        value = item.non_tensor_batch.get("session_id")
        if value is None:
            return None
        return int(value)

    def _global_steps(self, item: Any) -> int | None:
        value = item.non_tensor_batch.get("global_steps")
        if value is None:
            return None
        return int(value)

    def _recording(self, item: Any) -> RolloutScoreRecording:
        fields = self._tool_extra_fields(item)
        return RolloutScoreRecording(
            score_text=str(fields.get("scoring_text") or ""),
            reask_text=str(fields.get("reask_text") or ""),
            parse_status=str(fields.get("scoring_parse_status") or "missing"),
            scoring_elapsed_s=float(fields.get("scoring_elapsed_s") or 0.0),
            solve_generate_s=float(fields.get("solve_generate_s") or 0.0),
            scoring_generate_s=float(
                fields.get("scoring_generate_s") or 0.0
            ),
            reask_generate_s=float(fields.get("reask_generate_s") or 0.0),
            scoring_prompt_tokens=int(
                fields.get("scoring_prompt_tokens") or 0
            ),
            scoring_completion_tokens=int(
                fields.get("scoring_completion_tokens") or 0
            ),
        )

    def _segment_type(self, item: Any) -> SegmentType | None:
        value = self._first(item.non_tensor_batch.get("segment_type"))
        if value is None:
            return None
        try:
            return SegmentType(str(value))
        except ValueError:
            raise ValueError(
                f"unknown segment_type {value!r} on the rollout row"
            ) from None

    def _segment_fields(self, item: Any) -> Mapping[str, Any] | None:
        value = self._first(item.non_tensor_batch.get("segment_fields"))
        return value if isinstance(value, Mapping) else None

    def _tool_extra_fields(self, item: Any) -> Mapping[str, Any]:
        value = self._first(item.non_tensor_batch.get("tool_extra_fields"))
        return value if isinstance(value, Mapping) else {}

    def _first(self, value: Any) -> Any:
        if value is None:
            return None
        if hasattr(value, "item") and not isinstance(
            value, (str, bytes, list, tuple)
        ):
            try:
                return value.item()
            except (TypeError, ValueError):
                return value
        if isinstance(value, (list, tuple)) and value:
            return value[0]
        return value


class RewardDiagnosticsLog:
    """Append-only per-rollout reward diagnostics with one file per process."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None

    @classmethod
    def from_directory(cls, directory: str | None) -> RewardDiagnosticsLog:
        if not directory:
            return cls(None)
        return cls(Path(directory) / f"reward-diagnostics-{os.getpid()}.jsonl")

    def append(
        self,
        rows: Sequence[VerlRolloutRow],
        entries: Sequence[RolloutReward],
        penalties: Sequence[float] | None = None,
    ) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for index, (row, entry) in enumerate(zip(rows, entries)):
                penalty = (
                    float(penalties[index]) if penalties is not None else 0.0
                )
                handle.write(
                    json.dumps(self._payload(row, entry, penalty)) + "\n"
                )

    def _payload(
        self,
        row: VerlRolloutRow,
        entry: RolloutReward,
        penalty: float = 0.0,
    ) -> dict[str, object]:
        diagnostic = entry.diagnostic
        recording = row.recording
        return {
            "rollout_id": diagnostic.rollout_id,
            "group_id": row.group_id,
            "session_id": row.session_id,
            "global_steps": row.global_steps,
            "format": diagnostic.format,
            "outcome": diagnostic.outcome,
            "confidence": diagnostic.confidence,
            "parse_status": diagnostic.parse_status.value,
            "brier_term": diagnostic.brier_term,
            "reward_shape": diagnostic.reward_shape,
            "gate": diagnostic.gate,
            "shape_term": diagnostic.shape_term,
            "reward_tau": diagnostic.reward_tau,
            "reward": float(entry.reward) + penalty,
            "overlong_penalty": penalty,
            "gold_answer": row.gold_answer,
            "scoring_parse_status": recording.parse_status,
            "scoring_elapsed_s": recording.scoring_elapsed_s,
            "solve_generate_s": recording.solve_generate_s,
            "scoring_generate_s": recording.scoring_generate_s,
            "reask_generate_s": recording.reask_generate_s,
            "scoring_prompt_tokens": recording.scoring_prompt_tokens,
            "scoring_completion_tokens": recording.scoring_completion_tokens,
        }


class SegmentRewardDiagnosticsLog:
    """Append-only per-row reward diagnostics of the rubric-rlcr-st arm.

    The st arm expands each rollout into one solve row and one scoring row,
    each with its own reward contract, so its rows are written to a separate
    ``segment-reward-diagnostics-*.jsonl`` file. The old arm's
    ``RewardDiagnosticsLog`` files and their shape/tau consistency check stay
    untouched; ``RewardDiagnosticsSummary`` reads both and reports the st rows
    under ``by_segment``.
    """

    FILE_PREFIX = "segment-reward-diagnostics-"
    ARM_NAME = "rubric-rlcr-st"

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None

    @classmethod
    def from_directory(
        cls, directory: str | None
    ) -> SegmentRewardDiagnosticsLog:
        if not directory:
            return cls(None)
        return cls(
            Path(directory) / f"{cls.FILE_PREFIX}{os.getpid()}.jsonl"
        )

    def append(
        self,
        row: VerlRolloutRow,
        routed: RoutedSegmentReward,
        penalty: float = 0.0,
    ) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(self._payload(row, routed, penalty)) + "\n"
            )

    def _payload(
        self,
        row: VerlRolloutRow,
        routed: RoutedSegmentReward,
        penalty: float = 0.0,
    ) -> dict[str, object]:
        recording = row.recording
        fields = row.segment_fields or {}
        return {
            "arm": self.ARM_NAME,
            "rollout_id": row.rollout_id,
            "group_id": row.group_id,
            "question_group": fields.get("question_group"),
            "source_rollout_id": fields.get("source_rollout_id"),
            "session_id": row.session_id,
            "global_steps": row.global_steps,
            "segment_type": routed.segment_type.value,
            "format": int(bool(routed.accepted)),
            "outcome": int(routed.outcome),
            "confidence": routed.confidence,
            "parse_status": routed.parse_status.value,
            "failure_reason": (
                None
                if routed.failure_reason is None
                else routed.failure_reason.value
            ),
            "brier_term": float(routed.brier_term),
            "reward": float(routed.reward) + penalty,
            "overlong_penalty": float(penalty),
            "effective_tokens": int(routed.effective_tokens),
            "truncated": bool(routed.truncated),
            "accepted": bool(routed.accepted),
            "advantage": (
                None if routed.advantage is None else float(routed.advantage)
            ),
            "gold_answer": row.gold_answer,
            "scoring_parse_status": recording.parse_status,
            "scoring_elapsed_s": recording.scoring_elapsed_s,
            "solve_generate_s": recording.solve_generate_s,
            "scoring_generate_s": recording.scoring_generate_s,
            "reask_generate_s": recording.reask_generate_s,
            "scoring_prompt_tokens": recording.scoring_prompt_tokens,
            "scoring_completion_tokens": recording.scoring_completion_tokens,
        }


class GroupSlot:
    """Buffered rows of one ``uid`` group and the reward of each member."""

    def __init__(self, group_id: str, expected: int) -> None:
        self.group_id = group_id
        self.expected = expected
        self.rows: list[VerlRolloutRow] = []
        self.results: dict[str, RolloutReward] = {}
        self.event = asyncio.Event()
        self.done = False
        self.error: BaseException | None = None


class GroupScoreCoordinator:
    """Buffer rollouts by group and score each group once.

    The kernel imputes a failed confidence from the mean of valid confidences
    in the same group. verl hands one rollout at a time to ``run_single``, so
    this coordinator waits until ``group_size`` rows of one ``uid`` arrive,
    calls ``RewardEntry.score_batch`` once, and then releases every waiter
    with its own reward. ``reward.num_workers=1`` keeps one group in one
    process.
    """

    def __init__(
        self,
        entry_factory: RewardEntryFactory,
        group_size: int,
        timeout_s: float,
        diagnostics: RewardDiagnosticsLog,
        overlong_penalty: OverlongPenalty | None = None,
    ) -> None:
        self.entry_factory = entry_factory
        self.group_size = max(1, int(group_size))
        self.timeout_s = float(timeout_s)
        self.diagnostics = diagnostics
        self.overlong_penalty = overlong_penalty or OverlongPenalty()
        self.slots: dict[str, GroupSlot] = {}
        self.finished_groups: set[str] = set()

    async def score(self, row: VerlRolloutRow) -> RolloutReward:
        """Wait for the group and return this row's reward."""
        if row.group_id in self.finished_groups:
            return self._score_single(row)
        slot = self.slots.get(row.group_id)
        if slot is None or slot.done:
            slot = GroupSlot(row.group_id, self.group_size)
            self.slots[row.group_id] = slot
        slot.rows.append(row)
        if len(slot.rows) >= slot.expected:
            self._flush(slot)
        if not slot.event.is_set():
            try:
                await asyncio.wait_for(
                    slot.event.wait(), timeout=self.timeout_s
                )
            except asyncio.TimeoutError:
                self._flush(slot)
        if slot.error is not None:
            raise slot.error
        return slot.results[row.rollout_id]

    def _score_single(self, row: VerlRolloutRow) -> RolloutReward:
        config = self.entry_factory.config(ConfidenceSource.SCORING_SEGMENT)
        result = RecordedBatchScoring(
            config,
            policy=RecordedReplayPolicy().for_factory(
                self.entry_factory, config
            ),
        ).score(
            [row.record()],
            {row.rollout_id: row.recording},
        )
        penalties = [self.overlong_penalty.adjust(row.response_length)]
        self.diagnostics.append([row], result.entries, penalties)
        return result.entries[0]

    def _flush(self, slot: GroupSlot) -> None:
        if slot.done:
            return
        slot.done = True
        self.finished_groups.add(slot.group_id)
        self.slots.pop(slot.group_id, None)
        rows = list(slot.rows)
        records = [row.record() for row in rows]
        recordings = {row.rollout_id: row.recording for row in rows}
        try:
            config = self.entry_factory.config(
                ConfidenceSource.SCORING_SEGMENT
            )
            result = RecordedBatchScoring(
                config,
                policy=RecordedReplayPolicy().for_factory(
                    self.entry_factory, config
                ),
            ).score(records, recordings)
            penalties = [
                self.overlong_penalty.adjust(row.response_length)
                for row in rows
            ]
            self.diagnostics.append(rows, result.entries, penalties)
            slot.results = {
                item.diagnostic.rollout_id: item for item in result.entries
            }
        except BaseException as error:
            slot.error = error
        finally:
            slot.event.set()


class RewardDiagnosticsSummary:
    """Aggregates the per-rollout diagnostics files of one run."""

    SCORING_STATUSES = frozenset(
        {"success", "reasked_success", "imputed", "failed"}
    )
    HISTOGRAM_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    # The low-confidence bucket of the bimodal pilot. It is the harm-zone
    # boundary (about 0.353) rounded down for the default tau of 0.2; the
    # boundary moves with tau (about 0.313 at 0.4 and 0.413 at 0.1), so a tau
    # scan must read ``reward_tau`` from the summary instead of assuming that
    # this fixed bucket is just below the harm zone.
    LOW_CONFIDENCE_THRESHOLD = 0.35

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def compute(self) -> dict[str, object]:
        legacy = self._rows()
        segments = self._segment_rows()
        rows = legacy if legacy else segments
        if not rows:
            return self._empty()
        shape_counts, reward_tau = self._shape_provenance(legacy)
        summary = {
            "n": len(rows),
            "legacy_rows": len(legacy),
            "segment_rows": len(segments),
            "reward_shape": next(iter(shape_counts), None),
            "reward_shape_counts": shape_counts,
            "reward_tau": reward_tau,
            "groups": len({row["group_id"] for row in rows}),
            "format_mean": self._mean(rows, "format"),
            "outcome_mean": self._mean(rows, "outcome"),
            "accuracy": self._mean(rows, "outcome"),
            "brier_mean": self._mean(rows, "brier_term"),
            "reward_mean": self._mean(rows, "reward"),
            "overlong_penalty_mean": (
                sum(
                    float(row.get("overlong_penalty") or 0.0)
                    for row in rows
                )
                / len(rows)
            ),
            "parse_status_counts": self._status_counts(rows),
        }
        summary.update(self._shape_stats(rows))
        summary.update(self._parse_failure_rates(rows))
        summary.update(self._confidence_stats(rows))
        summary.update(self._scoring_stats(rows))
        summary["by_segment"] = self._segment_summary(segments)
        summary["by_step"] = self._step_summary(rows)
        return summary

    def write(self, path: Path) -> dict[str, object]:
        payload = self.compute()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return payload

    def _empty(self) -> dict[str, object]:
        return {
            "n": 0,
            "legacy_rows": 0,
            "segment_rows": 0,
            "groups": 0,
            "reward_shape": None,
            "reward_shape_counts": {},
            "reward_tau": None,
            "format_mean": None,
            "outcome_mean": None,
            "accuracy": None,
            "brier_mean": None,
            "reward_mean": None,
            "overlong_penalty_mean": None,
            "parse_status_counts": {},
            "reask_parse_failure_rate_before": None,
            "reask_parse_failure_rate_after": None,
            "reask_recovery_rate": None,
            "gate_mean": None,
            "low_confidence_mass": None,
            "low_confidence_accuracy": None,
            "confidence_mean": None,
            "confidence_std": None,
            "confidence_min": None,
            "confidence_max": None,
            "confidence_histogram": {},
            "scoring_elapsed_sum_s": 0.0,
            "scoring_elapsed_mean_s": None,
            "solve_generate_sum_s": 0.0,
            "scoring_generate_sum_s": 0.0,
            "reask_generate_sum_s": 0.0,
            "scoring_share_of_generation": None,
            "by_segment": {},
            "by_step": {},
        }

    def _shape_provenance(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, int], float | None]:
        """Return the one reward shape and tau these rows were scored with.

        One run directory holds one arm, so rows of two shapes (a resumed run
        that switched arms, or two launches sharing a directory) are never
        pooled: the means and pilot criteria would silently mix two reward
        definitions. Rows written before the shape column existed read back as
        the paper shape, which is what those runs used.
        """
        counts: dict[str, int] = {}
        for row in rows:
            shape = str(row.get("reward_shape") or "paper")
            counts[shape] = counts.get(shape, 0) + 1
        if len(counts) > 1:
            described = ", ".join(
                f"{shape} ({count} rows)" for shape, count in sorted(counts.items())
            )
            raise ValueError(
                "reward diagnostics hold more than one reward shape: "
                f"{described}; one run directory must hold one shape"
            )
        taus = {
            float(row["reward_tau"])
            for row in rows
            if row.get("reward_tau") is not None
        }
        if len(taus) > 1:
            raise ValueError(
                "reward diagnostics hold more than one reward tau: "
                f"{sorted(taus)}; one run directory must hold one tau"
            )
        return counts, next(iter(taus)) if taus else None

    def _rows(self) -> list[dict[str, Any]]:
        return self._read_glob("reward-diagnostics-*.jsonl")

    def _segment_rows(self) -> list[dict[str, Any]]:
        return self._read_glob(
            f"{SegmentRewardDiagnosticsLog.FILE_PREFIX}*.jsonl"
        )

    def _read_glob(self, pattern: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob(pattern)):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows

    def _segment_summary(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, dict[str, object]]:
        """Per-segment statistics of the rubric-rlcr-st diagnostics rows."""
        segment_types = sorted(
            {
                str(row["segment_type"])
                for row in rows
                if row.get("segment_type")
            }
        )
        summaries: dict[str, dict[str, object]] = {}
        for segment_type in segment_types:
            subset = [
                row
                for row in rows
                if str(row.get("segment_type")) == segment_type
            ]
            advantages = [
                float(row["advantage"])
                for row in subset
                if row.get("advantage") is not None
            ]
            confidences = {
                float(row["confidence"])
                for row in subset
                if row.get("accepted") and row.get("confidence") is not None
            }
            summaries[segment_type] = {
                "n": len(subset),
                "effective_tokens": sum(
                    int(row.get("effective_tokens") or 0) for row in subset
                ),
                "reward_mean": self._mean(subset, "reward"),
                "advantage_mean": (
                    sum(advantages) / len(advantages)
                    if advantages
                    else None
                ),
                "nonzero_advantage_proportion": (
                    sum(1 for value in advantages if value != 0.0)
                    / len(advantages)
                    if advantages
                    else None
                ),
                "unique_confidences": len(confidences),
                "accepted": sum(1 for row in subset if row.get("accepted")),
                "parse_failures": sum(
                    1
                    for row in subset
                    if row.get("parse_status") == ParseStatus.FAILED.value
                ),
                "truncated": sum(
                    1 for row in subset if row.get("truncated")
                ),
                "confidence_mean": self._optional_mean(subset, "confidence"),
                "brier_mean": self._mean(subset, "brier_term"),
                "accuracy": self._mean(subset, "outcome"),
            }
        return summaries

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.optional_mean",
            property="Arithmetic mean of present numeric row values for key.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "present numeric row values for key"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_reporting_omits_missing_values_instead_of_imputing",
            ),
        ),
    )
    def _optional_mean(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> float | None:
        values = [
            float(row[key])
            for row in rows
            if row.get(key) is not None
        ]
        return sum(values) / len(values) if values else None

    def _mean(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> float | None:
        values = [float(row[key]) for row in rows]
        return sum(values) / len(values) if values else None

    def _numeric(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> float:
        return sum(float(row.get(key) or 0.0) for row in rows)

    def _status_counts(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            status = str(row["parse_status"])
            counts[status] = counts.get(status, 0) + 1
        return counts

    def _shape_stats(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, object]:
        """Pilot criteria: the gate level and the low-confidence tail.

        ``low_confidence_mass`` and ``low_confidence_accuracy`` divide by the
        rows that carry a confidence value, the same population the confidence
        statistics use. The bucket is ``confidence <= 0.35`` inclusive; for the
        default tau of 0.2 that sits just below the bimodal harm-zone boundary
        (about 0.353), so the pilot measures the low-confidence tail itself.
        The boundary moves with tau, so compare the bucket against the
        ``reward_tau`` the summary reports.
        """
        gates = [
            float(row["gate"])
            for row in rows
            if row.get("gate") is not None
        ]
        scored = [
            row for row in rows if row.get("confidence") is not None
        ]
        low = [
            row
            for row in scored
            if float(row["confidence"]) <= self.LOW_CONFIDENCE_THRESHOLD
        ]
        return {
            "gate_mean": sum(gates) / len(gates) if gates else None,
            "low_confidence_mass": (
                len(low) / len(scored) if scored else None
            ),
            "low_confidence_accuracy": (
                sum(int(row["outcome"]) for row in low) / len(low)
                if low
                else None
            ),
        }

    def _parse_failure_rates(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, object]:
        scoring = [
            row for row in rows if row["parse_status"] in self.SCORING_STATUSES
        ]
        if not scoring:
            return {
                "reask_parse_failure_rate_before": None,
                "reask_parse_failure_rate_after": None,
                "reask_recovery_rate": None,
            }
        before = sum(
            row["parse_status"] in {"reasked_success", "imputed", "failed"}
            for row in scoring
        )
        after = sum(
            row["parse_status"] in {"imputed", "failed"} for row in scoring
        )
        recovered = sum(
            row["parse_status"] == "reasked_success" for row in scoring
        )
        return {
            "reask_parse_failure_rate_before": before / len(scoring),
            "reask_parse_failure_rate_after": after / len(scoring),
            "reask_recovery_rate": (
                recovered / before if before else None
            ),
        }

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.diagnostics_mean",
            property="Arithmetic mean of present row confidences.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "present row confidences"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_reporting_omits_missing_values_instead_of_imputing",
            ),
        ),
    )
    def _confidence_stats(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, object]:
        values = [
            float(row["confidence"])
            for row in rows
            if row.get("confidence") is not None
        ]
        if not values:
            return {
                "confidence_mean": None,
                "confidence_std": None,
                "confidence_min": None,
                "confidence_max": None,
                "confidence_histogram": {},
            }
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {
            "confidence_mean": mean,
            "confidence_std": math.sqrt(variance),
            "confidence_min": min(values),
            "confidence_max": max(values),
            "confidence_histogram": self._histogram(values),
        }

    def _histogram(self, values: Sequence[float]) -> dict[str, int]:
        histogram: dict[str, int] = {}
        for index in range(len(self.HISTOGRAM_EDGES) - 1):
            lower = self.HISTOGRAM_EDGES[index]
            upper = self.HISTOGRAM_EDGES[index + 1]
            last = index == len(self.HISTOGRAM_EDGES) - 2
            count = sum(
                lower <= value < upper
                if not last
                else lower <= value <= upper
                for value in values
            )
            histogram[f"{lower:.1f}-{upper:.1f}"] = count
        return histogram

    def _scoring_stats(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, object]:
        elapsed = self._numeric(rows, "scoring_elapsed_s")
        solve = self._numeric(rows, "solve_generate_s")
        scoring = self._numeric(rows, "scoring_generate_s")
        denominator = solve + scoring
        return {
            "scoring_elapsed_sum_s": elapsed,
            "scoring_elapsed_mean_s": elapsed / len(rows) if rows else None,
            "solve_generate_sum_s": solve,
            "scoring_generate_sum_s": scoring,
            "reask_generate_sum_s": self._numeric(
                rows, "reask_generate_s"
            ),
            "scoring_share_of_generation": (
                scoring / denominator if denominator > 0.0 else None
            ),
        }

    def _step_summary(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, dict[str, object]]:
        steps: dict[int, list[Mapping[str, Any]]] = {}
        for row in rows:
            step = row.get("global_steps")
            if step is None:
                continue
            steps.setdefault(int(step), []).append(row)
        summaries: dict[str, dict[str, object]] = {}
        for step in sorted(steps):
            step_rows = steps[step]
            payload: dict[str, object] = {
                "n": len(step_rows),
                "format_mean": self._mean(step_rows, "format"),
                "outcome_mean": self._mean(step_rows, "outcome"),
                "brier_mean": self._mean(step_rows, "brier_term"),
                "reward_mean": self._mean(step_rows, "reward"),
            }
            payload.update(self._shape_stats(step_rows))
            payload.update(self._parse_failure_rates(step_rows))
            confidence = self._confidence_stats(step_rows)
            payload["confidence_mean"] = confidence["confidence_mean"]
            payload.update(self._scoring_stats(step_rows))
            summaries[str(step)] = payload
        return summaries


class RewardExtraInfo:
    """The per-rollout audit fields verl writes next to the scalar reward."""

    def fields(
        self, entry: RolloutReward, overlong_penalty: float = 0.0
    ) -> dict[str, object]:
        """Map one kernel reward to verl's reward-extra-info contract."""
        diagnostic = entry.diagnostic
        return self._contract(
            reward=float(entry.reward),
            format_flag=diagnostic.format,
            outcome=diagnostic.outcome,
            brier_term=diagnostic.brier_term,
            confidence=diagnostic.confidence,
            parse_status=diagnostic.parse_status.value,
            overlong_penalty=overlong_penalty,
        )

    def segment_fields(
        self, routed: RoutedSegmentReward, overlong_penalty: float = 0.0
    ) -> dict[str, object]:
        """Map one rubric-rlcr-st segment reward to the same contract."""
        return self._contract(
            reward=float(routed.reward),
            format_flag=routed.accepted,
            outcome=routed.outcome,
            brier_term=routed.brier_term,
            confidence=routed.confidence,
            parse_status=routed.parse_status.value,
            overlong_penalty=overlong_penalty,
            extra={
                "segment_type": routed.segment_type.value,
                "effective_tokens": int(routed.effective_tokens),
                "truncated": bool(routed.truncated),
                "failure_reason": (
                    None
                    if routed.failure_reason is None
                    else routed.failure_reason.value
                ),
                "advantage": (
                    None
                    if routed.advantage is None
                    else float(routed.advantage)
                ),
            },
        )

    def _contract(
        self,
        *,
        reward: float,
        format_flag: object,
        outcome: int,
        brier_term: float,
        confidence: float | None,
        parse_status: str,
        overlong_penalty: float,
        extra: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "reward": reward + overlong_penalty,
            "format": int(bool(format_flag)),
            "outcome": int(outcome),
            "acc": int(outcome),
            "brier_term": float(brier_term),
            "overlong_penalty": float(overlong_penalty),
            "confidence": (
                -1.0 if confidence is None else float(confidence)
            ),
            "parse_status": parse_status,
        }
        if extra:
            payload.update(extra)
        return payload


class SegmentRewardHandler:
    """Routes one expanded rubric-rlcr-st row to its segment reward contract."""

    def __init__(
        self,
        config: ScoringTrainingConfig,
        router: DualSegmentRewardRouter,
        overlong_penalty: OverlongPenalty,
        reward_info: RewardExtraInfo | None = None,
        diagnostics: SegmentRewardDiagnosticsLog | None = None,
    ) -> None:
        self.config = config
        self.router = router
        self.overlong_penalty = overlong_penalty
        self.reward_info = reward_info or RewardExtraInfo()
        self.diagnostics = diagnostics or SegmentRewardDiagnosticsLog(None)

    def score(self, row: VerlRolloutRow) -> dict[str, Any]:
        routed = self.router.route(row)
        penalty = (
            self.overlong_penalty.adjust(row.response_length)
            if routed.segment_type is SegmentType.SOLVE
            else 0.0
        )
        self.diagnostics.append(row, routed, penalty)
        return {
            "reward_score": float(routed.reward) + penalty,
            "reward_extra_info": self.reward_info.segment_fields(
                routed, penalty
            ),
        }


class LegacyRolloutRewardScorer:
    """Scores one legacy rollout row directly or through the group coordinator."""

    def __init__(
        self,
        entry: RewardEntry | None,
        coordinator: GroupScoreCoordinator | None,
        overlong_penalty: OverlongPenalty,
        diagnostics: RewardDiagnosticsLog,
        reward_info: RewardExtraInfo | None = None,
    ) -> None:
        self.entry = entry
        self.coordinator = coordinator
        self.overlong_penalty = overlong_penalty
        self.diagnostics = diagnostics
        self.reward_info = reward_info or RewardExtraInfo()

    async def score(self, row: VerlRolloutRow) -> dict[str, Any]:
        if self.coordinator is not None:
            entry = await self.coordinator.score(row)
            return self._result(entry, row)
        result = self.entry.score_batch([row.record()])
        penalties = [self.overlong_penalty.adjust(row.response_length)]
        self.diagnostics.append([row], result.entries, penalties)
        return self._result(result.entries[0], row)

    def _result(
        self, entry: RolloutReward, row: VerlRolloutRow
    ) -> dict[str, Any]:
        penalty = self.overlong_penalty.adjust(row.response_length)
        return {
            "reward_score": float(entry.reward) + penalty,
            "reward_extra_info": self.reward_info.fields(entry, penalty),
        }


class VerlRewardManager:
    """The reward manager verl instantiates through its importlib source."""

    DEFAULT_REWARD_NUM_WORKERS = 8

    def __init__(
        self,
        config: Any = None,
        tokenizer: Any = None,
        compute_score: Any = None,
        reward_router_address: Any = None,
        reward_model_tokenizer: Any = None,
        reward_entry: RewardEntry | None = None,
        diagnostics: RewardDiagnosticsLog | None = None,
        confidence_source: ConfidenceSource | str | None = None,
        group_size: int | None = None,
        group_timeout_s: float | None = None,
        overlong_penalty: OverlongPenalty | None = None,
        scoring_arm: str | None = None,
        scoring_config: ScoringTrainingConfig | None = None,
        segment_router: DualSegmentRewardRouter | None = None,
        segment_diagnostics: SegmentRewardDiagnosticsLog | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.compute_score = compute_score
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.reader = VerlRolloutReader(tokenizer)
        self.diagnostics = diagnostics or RewardDiagnosticsLog.from_directory(
            os.environ.get("CYGNUS_REWARD_DIAGNOSTICS_DIR")
        )
        self.overlong_penalty = (
            overlong_penalty or OverlongPenalty.from_config(config)
        )
        arm = (
            scoring_arm
            if scoring_arm is not None
            else os.environ.get("CYGNUS_SCORING_ARM", "")
        )
        self.segment_handler: SegmentRewardHandler | None = None
        self.legacy_scorer: LegacyRolloutRewardScorer | None = None
        if arm == ARM_NAME:
            self.segment_handler = SegmentRewardHandler(
                config=scoring_config
                or ScoringTrainingConfig.from_environment(os.environ),
                router=segment_router or DualSegmentRewardRouter(tokenizer),
                overlong_penalty=self.overlong_penalty,
                diagnostics=segment_diagnostics
                or self._segment_diagnostics(),
            )
            return
        source = self._source(confidence_source)
        coordinator = None
        if reward_entry is not None:
            entry = reward_entry
        elif source is ConfidenceSource.SCORING_SEGMENT:
            coordinator_group_size = self._group_size(group_size)
            self._require_single_reward_worker(coordinator_group_size)
            coordinator = GroupScoreCoordinator(
                entry_factory=RewardEntryFactory(),
                group_size=coordinator_group_size,
                timeout_s=self._group_timeout(group_timeout_s),
                diagnostics=self.diagnostics,
                overlong_penalty=self.overlong_penalty,
            )
            entry = None
        else:
            entry = RewardEntryFactory().create(source)
        self.legacy_scorer = LegacyRolloutRewardScorer(
            entry=entry,
            coordinator=coordinator,
            overlong_penalty=self.overlong_penalty,
            diagnostics=self.diagnostics,
        )

    @property
    def reward_entry(self) -> RewardEntry | None:
        if self.legacy_scorer is None:
            return None
        return self.legacy_scorer.entry

    @property
    def coordinator(self) -> GroupScoreCoordinator | None:
        if self.legacy_scorer is None:
            return None
        return self.legacy_scorer.coordinator

    @property
    def scoring_config(self) -> ScoringTrainingConfig | None:
        if self.segment_handler is None:
            return None
        return self.segment_handler.config

    @property
    def segment_router(self) -> DualSegmentRewardRouter | None:
        if self.segment_handler is None:
            return None
        return self.segment_handler.router

    async def run_single(self, data: Any) -> dict[str, Any]:
        if len(data) == 0:
            return {"reward_score": 0.0, "reward_extra_info": {}}
        row = self.reader.row(data[0], 0)
        if self.segment_handler is not None:
            return self.segment_handler.score(row)
        return await self.legacy_scorer.score(row)

    def _segment_diagnostics(self) -> SegmentRewardDiagnosticsLog:
        directory = os.environ.get("CYGNUS_REWARD_DIAGNOSTICS_DIR")
        if directory is None and self.diagnostics.path is not None:
            directory = str(self.diagnostics.path.parent)
        return SegmentRewardDiagnosticsLog.from_directory(directory)

    def _source(
        self, explicit: ConfidenceSource | str | None
    ) -> ConfidenceSource:
        if explicit is not None:
            return ConfidenceSource(explicit)
        return ConfidenceSource(
            os.environ.get("CYGNUS_CONFIDENCE_SOURCE", ConfidenceSource.NONE.value)
        )

    def _group_size(self, explicit: int | None) -> int:
        if explicit is not None:
            return max(1, int(explicit))
        from_config = self._group_size_from_config()
        if from_config is not None:
            return max(1, from_config)
        return max(1, int(os.environ.get("CYGNUS_ROLLOUT_N", "1")))

    def _group_size_from_config(self) -> int | None:
        if self.config is None or not hasattr(self.config, "get"):
            return None
        actor = self.config.get("actor_rollout_ref")
        if actor is None:
            return None
        rollout = actor.get("rollout")
        if rollout is None:
            return None
        value = rollout.get("n")
        return int(value) if value is not None else None

    def _group_timeout(self, explicit: float | None) -> float:
        if explicit is not None:
            return float(explicit)
        return float(os.environ.get("CYGNUS_GROUP_TIMEOUT_S", "600"))

    def _require_single_reward_worker(self, group_size: int) -> None:
        """Reject configs that scatter one uid group across reward workers."""
        if group_size <= 1:
            return
        configured = self._configured_reward_num_workers()
        if configured == 1:
            return
        actual = (
            configured
            if configured is not None
            else self.DEFAULT_REWARD_NUM_WORKERS
        )
        origin = "configured" if configured is not None else "verl default"
        raise ValueError(
            "group confidence imputation requires reward.num_workers=1, "
            f"but reward.num_workers is {actual} ({origin}). "
            "Set reward.num_workers=1 in the launch command or config."
        )

    def _configured_reward_num_workers(self) -> int | None:
        if self.config is None or not hasattr(self.config, "get"):
            return None
        reward = self.config.get("reward")
        if reward is None or not hasattr(reward, "get"):
            return None
        value = reward.get("num_workers")
        return int(value) if value is not None else None

    @classmethod
    def assemble_rm_scores(cls, data: Any, scores: Sequence[float]) -> Any:
        """Assemble per-sample rewards into verl's token-level score tensor."""
        responses = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        prompt_length = data.batch["prompts"].size(1)
        template = responses.float()
        rm_scores = template.new_zeros(responses.shape)
        for index, score in enumerate(scores):
            valid_response_length = int(
                attention_mask[index, prompt_length:].sum()
            )
            if valid_response_length > 0:
                rm_scores[index, valid_response_length - 1] = float(score)
        return rm_scores
