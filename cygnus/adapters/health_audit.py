"""Versioned per-rollout evidence for the existing health check flow.

Schema v1 uses ``health_rollouts.jsonl`` for one flat record per rollout and
``health_payloads.jsonl`` for UTF-8 texts. Every text reference is
``sha256:<hex digest of UTF-8 bytes>``. Payloads contain question, solve,
scoring, confidence reask, and gold answer, so correctness can be recomputed
offline. Files are append-only and flushed per rollout. No large fixture or
experiment log belongs in Git.

Public reader API:

- ``HealthAuditReader(path).read(step=None)`` returns immutable v1 DTOs in
  stable step/slice/rollout order.
- ``read_text(ref)`` resolves and verifies one persisted text payload.
- ``rollout_record(audit)`` restores the original reward input.
- ``HealthAuditReconciler.reconcile(...)`` validates and recomputes original
  aggregate health metrics without generation.

The v1 identity is ``(run_name, health_step, slice_index, rollout_index)``.
``rollout_id`` remains ``health-{slice_index}:{rollout_index}``. ``source_index``
is the original dataset row; ``question_hash`` and ``gold_answer_hash`` are
unprefixed SHA-256 hex strings. ``confidence_initial`` is the first scoring
parse, ``confidence_scored`` is after confidence reask, and
``confidence_final`` is after the existing group imputation. ``parse_status``
is the reward diagnostic status; ``scoring_parse_status`` is the raw scoring
status (including ``missing`` for an absent scoring segment).
``answer_reask_used`` is always false in this health flow: the paper's answer
fallback was not executed. ``generation_status``, ``error_type``, and
``error_stage`` distinguish failures from a normal empty answer.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Protocol

from cygnus.adapters.verl_reward import (
    RecordedScorer,
    RewardEntryFactory,
)
from cygnus.reward.model import ConfidenceSource, RolloutRecord
from cygnus.reward.rules import AnswerExtractor


HEALTH_AUDIT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class HealthAuditPayload:
    """A text artifact addressed by the SHA-256 of its UTF-8 bytes."""

    ref: str
    text: str

    @classmethod
    def create(cls, text: str) -> HealthAuditPayload:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return cls(ref=f"sha256:{digest}", text=text)

    def as_row(self) -> dict[str, object]:
        return {"ref": self.ref, "text": self.text}


@dataclass(frozen=True)
class HealthRolloutAudit:
    """Stable, JSON-serializable facts for one normal or failed rollout."""

    schema_version: int
    run_name: str
    source_revision: str
    health_step: int
    slice_index: int
    source_index: int
    question_hash: str
    question_ref: str
    rollout_index: int
    rollout_id: str
    generation_status: str
    solve_text_ref: str
    solve_token_count: int
    solve_finish_reason: str | None
    solve_weight_step: int | None
    scoring_text_ref: str
    scoring_token_count: int
    scoring_finish_reason: str | None
    scoring_weight_step: int | None
    reask_text_ref: str
    reask_token_count: int
    reask_finish_reason: str | None
    reask_weight_step: int | None
    reask_used: bool
    answer_reask_used: bool
    candidate_answer: str | None
    gold_answer_ref: str
    gold_answer_hash: str
    format_valid: bool
    outcome_train: int
    confidence_initial: float | None
    confidence_scored: float | None
    confidence_final: float | None
    parse_status: str
    scoring_parse_status: str
    brier_term: float
    reward: float
    error_type: str | None
    error_stage: str | None
    error_message: str | None
    payloads: tuple[HealthAuditPayload, ...] = ()

    PAYLOAD_FIELD: ClassVar[str] = "payloads"

    def as_row(self) -> dict[str, object]:
        """Return the persisted flat row; payload text is stored separately."""
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name != self.PAYLOAD_FIELD
        }

    @classmethod
    def from_row(cls, row: Any) -> HealthRolloutAudit:
        """Validate the exact v1 field contract before constructing a record."""
        if not isinstance(row, dict):
            raise ValueError("health audit row must be a JSON object")
        expected = {
            field.name for field in fields(cls)
            if field.name != cls.PAYLOAD_FIELD
        }
        actual = set(row)
        if actual != expected:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise ValueError(
                f"health audit schema mismatch; missing={missing}, "
                f"unknown={unknown}"
            )
        if row["schema_version"] != HEALTH_AUDIT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported health audit schema_version: "
                f"{row['schema_version']!r}"
            )
        return cls(**row)


class HealthAuditSink(Protocol):
    """Append-only boundary used by the health runner."""

    def append(self, step: int, audit: HealthRolloutAudit) -> None:
        """Persist one completed rollout fact or raise a visible error."""


class HealthAuditFactory:
    """Compose generation, reward, and identity facts into one audit DTO."""

    def __init__(self, answer_extractor: AnswerExtractor | None = None) -> None:
        self.answer_extractor = answer_extractor or AnswerExtractor()

    def build(
        self,
        step: int,
        entry: Any,
        rollout_index: int,
        result: Any,
        reward: Any,
        run_name: str,
        source_revision: str,
    ) -> HealthRolloutAudit:
        record = result.record
        scoring = result.scoring
        payloads = tuple(
            HealthAuditPayload.create(text)
            for text in (
                entry.question,
                record.solve_segment,
                record.gold_answer,
                scoring.score_text if scoring is not None else "",
                scoring.reask_text if scoring is not None else "",
            )
        )
        question, solve, gold, scoring_text, reask_text = payloads
        diagnostic = reward.diagnostic
        return HealthRolloutAudit(
            schema_version=HEALTH_AUDIT_SCHEMA_VERSION,
            run_name=run_name,
            source_revision=source_revision,
            health_step=int(step),
            slice_index=entry.slice_index,
            source_index=entry.source_index,
            question_hash=question.ref.removeprefix("sha256:"),
            question_ref=question.ref,
            rollout_index=rollout_index,
            rollout_id=record.rollout_id,
            generation_status="failed" if result.error else "completed",
            solve_text_ref=solve.ref,
            solve_token_count=result.answer_length_tokens,
            solve_finish_reason=result.solve_finish_reason,
            solve_weight_step=result.solve_weight_step,
            scoring_text_ref=scoring_text.ref,
            scoring_token_count=(
                scoring.scoring_response_tokens if scoring is not None else 0
            ),
            scoring_finish_reason=(
                scoring.scoring_finish_reason if scoring is not None else None
            ),
            scoring_weight_step=(
                scoring.weight_step if scoring is not None else None
            ),
            reask_text_ref=reask_text.ref,
            reask_token_count=(
                scoring.reask_response_tokens if scoring is not None else 0
            ),
            reask_finish_reason=(
                scoring.reask_finish_reason if scoring is not None else None
            ),
            reask_weight_step=(
                scoring.reask_weight_step if scoring is not None else None
            ),
            reask_used=bool(
                scoring is not None
                and scoring.parse_status.value
                in {"reasked_success", "failed"}
            ),
            answer_reask_used=False,
            candidate_answer=self.answer_extractor.last_answer(
                record.solve_segment
            ),
            gold_answer_ref=gold.ref,
            gold_answer_hash=gold.ref.removeprefix("sha256:"),
            format_valid=bool(diagnostic.format),
            outcome_train=diagnostic.outcome,
            confidence_initial=(
                scoring.confidence_initial if scoring is not None else None
            ),
            confidence_scored=(
                scoring.confidence if scoring is not None else None
            ),
            confidence_final=diagnostic.confidence,
            parse_status=diagnostic.parse_status.value,
            scoring_parse_status=(
                scoring.parse_status.value
                if scoring is not None
                else result.recording.parse_status
            ),
            brier_term=diagnostic.brier_term,
            reward=reward.reward,
            error_type=result.error_type,
            error_stage=result.error_stage,
            error_message=result.error,
            payloads=payloads,
        )


class HealthAuditRecorder:
    """Per-run unit of work that appends complete groups as they finish."""

    def __init__(
        self,
        step: int,
        entries: list[Any],
        rollouts_per_question: int,
        run_name: str,
        source_revision: str,
        sink: HealthAuditSink,
        factory: HealthAuditFactory,
    ) -> None:
        self.step = int(step)
        self.rollouts_per_question = int(rollouts_per_question)
        self.run_name = run_name
        self.source_revision = source_revision
        self.sink = sink
        self.factory = factory
        self.entries = {entry.slice_index: entry for entry in entries}
        self.pending: dict[int, dict[int, Any]] = {
            entry.slice_index: {} for entry in entries
        }
        self.rewards: dict[str, Any] = {}
        self.audits: dict[str, HealthRolloutAudit] = {}

    def append(self, entry: Any, rollout_index: int, result: Any) -> None:
        """Score and append a group once all its original rollouts exist."""
        group = self.pending[entry.slice_index]
        group[rollout_index] = result
        independent = self._independent_confidence(result)
        if len(group) < self.rollouts_per_question and independent is None:
            return
        scoring_records = (
            [result]
            if independent is not None
            and len(group) < self.rollouts_per_question
            else [group[index] for index in sorted(group)]
        )
        recordings = {
            item.record.rollout_id: item.recording for item in scoring_records
        }
        batch = RewardEntryFactory().create(
            ConfidenceSource.SCORING_SEGMENT,
            RecordedScorer(recordings),
        ).score_batch([item.record for item in scoring_records])
        for item, reward in zip(scoring_records, batch.entries):
            self.rewards[item.record.rollout_id] = reward
        if len(group) < self.rollouts_per_question:
            completed = [(rollout_index, result)]
        else:
            completed = [
                (index, group[index])
                for index in sorted(group)
                if group[index].record.rollout_id not in self.audits
            ]
        for index, item in completed:
            audit = self.factory.build(
                self.step,
                entry,
                index,
                item,
                self.reward_for(item),
                self.run_name,
                self.source_revision,
            )
            self.sink.append(self.step, audit)
            self.audits[item.record.rollout_id] = audit

    def _independent_confidence(self, result: Any) -> float | None:
        if result.error is not None:
            return None
        if result.scoring is None:
            return None
        return result.scoring.confidence

    def reward_for(self, result: Any) -> Any:
        """Return the same reward DTO used for the persisted record."""
        return self.rewards[result.record.rollout_id]


class HealthAuditWriter:
    """Append payload and record JSONL, flushing each completed rollout."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.records_path = self.output_dir / "health_rollouts.jsonl"
        self.payload_path = self.output_dir / "health_payloads.jsonl"
        self.known_payloads: set[str] = set()
        self.append_lock = threading.Lock()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.payload_path.is_file():
            with self.payload_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        self.known_payloads.add(str(json.loads(line)["ref"]))

    def append(self, step: int, audit: HealthRolloutAudit) -> None:
        """Write payloads before their record; never swallow an I/O error."""
        if int(step) != audit.health_step:
            raise ValueError("health audit append step does not match record")
        with self.append_lock:
            with self.payload_path.open("a", encoding="utf-8") as handle:
                for payload in audit.payloads:
                    if payload.ref in self.known_payloads:
                        continue
                    handle.write(
                        json.dumps(payload.as_row(), ensure_ascii=False) + "\n"
                    )
                    self.known_payloads.add(payload.ref)
                handle.flush()
            with self.records_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(audit.as_row(), ensure_ascii=False) + "\n"
                )
                handle.flush()


class HealthAuditReader:
    """Read a v1 record snapshot and verify referenced UTF-8 payloads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.payload_path = self.path.with_name("health_payloads.jsonl")
        self.payload_cache: dict[str, str] = {}
        self.payload_signature: tuple[int, int] | None = None

    def read(self, step: int | None = None) -> list[HealthRolloutAudit]:
        """Return records in append order; a missing log means no evidence."""
        if not self.path.is_file():
            return []
        records = []
        with self.path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = HealthRolloutAudit.from_row(json.loads(line))
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"{self.path}:{line_number}: {error}"
                    ) from error
                if step is None or record.health_step == step:
                    records.append(record)
        return sorted(
            records,
            key=lambda record: (
                record.health_step,
                record.slice_index,
                record.rollout_index,
            ),
        )

    def read_text(self, ref: str) -> str:
        """Resolve a stable reference and reject missing or altered text."""
        payloads = self._payloads()
        try:
            return payloads[ref]
        except KeyError as error:
            raise FileNotFoundError(f"health payload not found: {ref}") from error

    def rollout_record(self, audit: HealthRolloutAudit) -> RolloutRecord:
        """Restore the reward input, including the original response and gold."""
        question = self.read_text(audit.question_ref)
        question_hash = hashlib.sha256(question.encode("utf-8")).hexdigest()
        if question_hash != audit.question_hash:
            raise ValueError("health question hash does not match its payload")
        return RolloutRecord(
            rollout_id=audit.rollout_id,
            group_id=f"health:{audit.slice_index}",
            question=question,
            solve_segment=self.read_text(audit.solve_text_ref),
            gold_answer=self.read_text(audit.gold_answer_ref),
        )

    def _payloads(self) -> dict[str, str]:
        if not self.payload_path.is_file():
            return {}
        stat = self.payload_path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        if signature == self.payload_signature:
            return self.payload_cache
        payloads: dict[str, str] = {}
        with self.payload_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                ref = str(row["ref"])
                text = str(row["text"])
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if ref != f"sha256:{digest}":
                    raise ValueError(
                        f"{self.payload_path}:{line_number}: payload hash "
                        "mismatch"
                    )
                previous = payloads.get(ref)
                if previous is not None and previous != text:
                    raise ValueError(f"conflicting health payload: {ref}")
                payloads[ref] = text
        self.payload_cache = payloads
        self.payload_signature = signature
        return payloads

