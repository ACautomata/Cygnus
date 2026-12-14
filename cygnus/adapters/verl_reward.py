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
from typing import Any, Sequence

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RolloutReward, RewardEntry
from cygnus.reward.model import (
    MAX_REWARD_TAU,
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.scorer import ReaskRequest, Scorer


class AbsentScorer:
    """Null scorer used when the confidence source needs no model call."""

    def score(self, request: Any) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )

    def reask(self, request: ReaskRequest) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )


class RewardEntryFactory:
    """Builds the kernel entry for one confidence source.

    The reward shape follows the ``CYGNUS_CONFIDENCE_SOURCE`` convention:
    ``CYGNUS_REWARD_SHAPE`` selects ``paper`` (default) or ``bimodal``, and
    ``CYGNUS_REWARD_TAU`` sets the bimodal gate width (default ``0.2``). An
    unreadable value raises instead of silently falling back, so a mistyped
    experiment configuration cannot contaminate a run. Explicit arguments,
    or constructor values, take precedence over the environment and exist for
    tests and callers that know the shape.
    """

    DEFAULT_SHAPE = RewardShapeKind.PAPER.value
    DEFAULT_TAU = "0.2"

    def __init__(
        self,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
    ) -> None:
        # Explicit constructor values let an offline tool (the health replay)
        # name the shape and tau it audits without rewriting the environment.
        self.default_shape = shape
        self.default_tau = tau

    def create(
        self,
        source: ConfidenceSource,
        scorer: Scorer | None = None,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
    ) -> RewardEntry:
        confidence_parser = ConfidenceParser()
        return RewardEntry(
            scorer=scorer or AbsentScorer(),
            config=RewardConfig(
                source,
                reward_shape=self._shape(shape),
                reward_tau=self._tau(tau),
            ),
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )

    def configured_shape(self) -> RewardShapeKind:
        """Return the shape an unparameterized ``create`` call would use."""
        return self._shape(None)

    def configured_tau(self) -> float:
        """Return the tau an unparameterized ``create`` call would use."""
        return self._tau(None)

    def _shape(
        self, explicit: RewardShapeKind | str | None
    ) -> RewardShapeKind:
        if explicit is not None:
            raw = explicit
        elif self.default_shape is not None:
            raw = self.default_shape
        else:
            raw = os.environ.get("CYGNUS_REWARD_SHAPE", self.DEFAULT_SHAPE)
        try:
            return RewardShapeKind(raw)
        except ValueError as error:
            raise ValueError(
                "CYGNUS_REWARD_SHAPE must be 'paper' or 'bimodal', "
                f"got {raw!r}"
            ) from error

    def _tau(self, explicit: float | str | None) -> float:
        if explicit is not None:
            raw = explicit
        elif self.default_tau is not None:
            raw = self.default_tau
        else:
            raw = os.environ.get("CYGNUS_REWARD_TAU", self.DEFAULT_TAU)
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"CYGNUS_REWARD_TAU must be a number, got {raw!r}"
            ) from error
        if not 0.0 < value <= MAX_REWARD_TAU:
            raise ValueError(
                "CYGNUS_REWARD_TAU must be a finite width in "
                f"(0, {MAX_REWARD_TAU}], got {raw!r}"
            )
        return value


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


class RolloutScoreRecording:
    """Scoring-segment facts recorded by the AgentLoop for one rollout.

    This is a plain class, not a dataclass: verl loads this module through
    ``importlib.util.module_from_spec`` without registering it in
    ``sys.modules``, and Python's dataclass machinery fails in that case.
    """

    def __init__(
        self,
        score_text: str = "",
        reask_text: str = "",
        parse_status: str = "missing",
        scoring_elapsed_s: float = 0.0,
        solve_generate_s: float = 0.0,
        scoring_generate_s: float = 0.0,
        reask_generate_s: float = 0.0,
        scoring_prompt_tokens: int = 0,
        scoring_completion_tokens: int = 0,
    ) -> None:
        self.score_text = score_text
        self.reask_text = reask_text
        self.parse_status = parse_status
        self.scoring_elapsed_s = scoring_elapsed_s
        self.solve_generate_s = solve_generate_s
        self.scoring_generate_s = scoring_generate_s
        self.reask_generate_s = reask_generate_s
        self.scoring_prompt_tokens = scoring_prompt_tokens
        self.scoring_completion_tokens = scoring_completion_tokens


class RecordedScorer:
    """Kernel ``Scorer`` backed by the AgentLoop's recorded scoring texts."""

    def __init__(
        self, recordings: Mapping[str, RolloutScoreRecording]
    ) -> None:
        self.recordings = dict(recordings)

    def score(self, request: Any) -> str:
        return self._recording(request.record.rollout_id).score_text

    def reask(self, request: ReaskRequest) -> str:
        return self._recording(request.record.rollout_id).reask_text

    def _recording(self, rollout_id: str) -> RolloutScoreRecording:
        return self.recordings.get(rollout_id, RolloutScoreRecording())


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
    ) -> None:
        self.rollout_id = rollout_id
        self.solve_segment = solve_segment
        self.question = question
        self.gold_answer = gold_answer
        self.group_id = group_id
        self.index = index
        self.session_id = session_id
        self.global_steps = global_steps
        self.recording = recording
        self.response_length = int(response_length)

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

    def _tool_extra_fields(self, item: Any) -> Mapping[str, Any]:
        value = item.non_tensor_batch.get("tool_extra_fields")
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
        entry = self.entry_factory.create(
            ConfidenceSource.SCORING_SEGMENT,
            RecordedScorer({row.rollout_id: row.recording}),
        )
        result = entry.score_batch([row.record()])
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
            entry = self.entry_factory.create(
                ConfidenceSource.SCORING_SEGMENT, RecordedScorer(recordings)
            )
            result = entry.score_batch(records)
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
        rows = self._rows()
        if not rows:
            return self._empty()
        shape_counts, reward_tau = self._shape_provenance(rows)
        summary = {
            "n": len(rows),
            "reward_shape": next(iter(shape_counts)),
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
        rows: list[dict[str, Any]] = []
        for path in sorted(
            self.directory.glob("reward-diagnostics-*.jsonl")
        ):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows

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
        return {
            "reward": float(entry.reward) + overlong_penalty,
            "format": int(diagnostic.format),
            "outcome": int(diagnostic.outcome),
            "acc": int(diagnostic.outcome),
            "brier_term": float(diagnostic.brier_term),
            "overlong_penalty": float(overlong_penalty),
            "confidence": (
                -1.0
                if diagnostic.confidence is None
                else float(diagnostic.confidence)
            ),
            "parse_status": diagnostic.parse_status.value,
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
        source = self._source(confidence_source)
        self.reward_entry: RewardEntry | None = None
        self.coordinator: GroupScoreCoordinator | None = None
        if reward_entry is not None:
            self.reward_entry = reward_entry
        elif source is ConfidenceSource.SCORING_SEGMENT:
            coordinator_group_size = self._group_size(group_size)
            self._require_single_reward_worker(coordinator_group_size)
            self.coordinator = GroupScoreCoordinator(
                entry_factory=RewardEntryFactory(),
                group_size=coordinator_group_size,
                timeout_s=self._group_timeout(group_timeout_s),
                diagnostics=self.diagnostics,
                overlong_penalty=self.overlong_penalty,
            )
        else:
            self.reward_entry = RewardEntryFactory().create(source)

    async def run_single(self, data: Any) -> dict[str, Any]:
        if len(data) == 0:
            return {"reward_score": 0.0, "reward_extra_info": {}}
        row = self.reader.row(data[0], 0)
        if self.coordinator is not None:
            entry = await self.coordinator.score(row)
            return self._result(entry, row)
        result = self.reward_entry.score_batch([row.record()])
        penalties = [self.overlong_penalty.adjust(row.response_length)]
        self.diagnostics.append([row], result.entries, penalties)
        return self._result(result.entries[0], row)

    def _result(
        self, entry: RolloutReward, row: VerlRolloutRow
    ) -> dict[str, Any]:
        penalty = self.overlong_penalty.adjust(row.response_length)
        return {
            "reward_score": float(entry.reward) + penalty,
            "reward_extra_info": RewardExtraInfo().fields(entry, penalty),
        }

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
