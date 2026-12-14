"""Versioned per-rollout evidence for the existing health check flow.

Schema v2 uses ``health_rollouts.jsonl`` for one flat record per rollout and
``health_payloads.jsonl`` for UTF-8 texts. Every text reference is
``sha256:<hex digest of UTF-8 bytes>``. Payloads contain question, solve,
scoring, confidence reask, and gold answer, so correctness can be recomputed
offline. Files are append-only and flushed per rollout. No large fixture or
experiment log belongs in Git.

Public reader API:

- ``HealthAuditReader(path).read(step=None)`` returns immutable v2 DTOs in
  stable step/slice/rollout order.
- ``read_text(ref)`` resolves and verifies one persisted text payload.
- ``rollout_record(audit)`` restores the original reward input.
- ``HealthAuditReconciler.reconcile(...)`` validates and recomputes original
  aggregate health metrics without generation.

The v2 identity is ``(run_name, health_step, slice_index, rollout_index)``.
``rollout_id`` remains ``health-{slice_index}:{rollout_index}``. ``source_index``
is the original dataset row; ``question_hash`` and ``gold_answer_hash`` are
unprefixed SHA-256 hex strings. ``confidence_initial`` is the first scoring
parse, ``confidence_scored`` is after confidence reask, and
``confidence_final`` is after the existing group imputation. ``parse_status``
is the reward diagnostic status; ``scoring_parse_status`` is the raw scoring
status (including ``missing`` for an absent scoring segment). ``reward_shape``,
``gate``, and ``shape_term`` record the reward shape that produced the reward;
rows written before those fields existed read back as the paper shape.
``answer_reask_used`` is always false in this health flow: the paper's answer
fallback was not executed. ``generation_status``, ``error_type``, and
``error_stage`` distinguish failures from a normal empty answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Protocol

from cygnus.adapters.verl_reward import (
    RecordedScorer,
    RewardEntryFactory,
)
from cygnus.health.attempts import (
    LEGACY_ATTEMPT_ID,
    HealthAttemptSelection,
)
from cygnus.reward.model import ConfidenceSource, RewardShapeKind, RolloutRecord
from cygnus.reward.rules import AnswerExtractor

HEALTH_AUDIT_SCHEMA_VERSION = 2
LOGGER = logging.getLogger("cygnus.health.audit")


class JsonlSnapshot:
    """Decode JSONL one line at a time and locate only a torn final line."""

    def iter_rows(self, path: Path, *, mark_unterminated: bool = False):
        """Yield ``(line number, JSON value)`` without loading the file."""
        if not path.is_file():
            return
        last_offset = max(path.stat().st_size - 1, 0)
        with path.open("rb") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                complete = line.endswith(b"\n")
                try:
                    text = line.decode("utf-8")
                except UnicodeDecodeError as error:
                    if complete or handle.tell() <= last_offset:
                        raise ValueError(
                            f"{path}:{line_number}: invalid UTF-8: {error}"
                        ) from error
                    yield line_number, _TornLine("truncated UTF-8")
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as error:
                    if not complete and handle.tell() > last_offset:
                        yield line_number, _TornLine(error.msg)
                        continue
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                if mark_unterminated and not complete and handle.tell() > last_offset:
                    yield line_number, _TornLine("complete JSON without final newline")
                    continue
                yield line_number, row

    def read(self, path: Path) -> tuple[list[tuple[int, object]], list[str]]:
        rows = []
        torn = []
        for line_number, row in self.iter_rows(path):
            if isinstance(row, _TornLine):
                torn.append(f"{path}:{line_number}: {row}")
            else:
                rows.append((line_number, row))
        return rows, torn

    def repair_for_append(self, path: Path) -> list[str]:
        """Remove an incomplete tail, or add its missing record boundary."""
        damaged = []
        for line_number, row in self.iter_rows(path, mark_unterminated=True):
            if isinstance(row, _TornLine):
                damaged.append((line_number, row))
        if not damaged:
            return []
        torn = [f"{path}:{line}: {row}" for line, row in damaged]
        if str(damaged[-1][1]) == "complete JSON without final newline":
            with path.open("ab") as handle:
                handle.write(b"\n")
            return torn
        complete_end = 0
        with path.open("rb") as handle:
            for line in handle:
                if line.endswith(b"\n"):
                    complete_end = handle.tell()
        with path.open("r+b") as handle:
            handle.truncate(complete_end)
        return torn


@dataclass(frozen=True)
class _TornLine:
    message: str

    def __str__(self) -> str:
        return self.message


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
    attempt_id: str = LEGACY_ATTEMPT_ID
    reward_shape: str = "paper"
    gate: float | None = None
    shape_term: float | None = None
    # The gate width the reward used. It is meaningful only for the bimodal
    # shape, so paper runs record ``None``; a bimodal run records the tau its
    # ``RewardConfig`` carried, so replay can prove it used the same value.
    reward_tau: float | None = None

    PAYLOAD_FIELD: ClassVar[str] = "payloads"
    OPTIONAL_ROW_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"attempt_id", "reward_shape", "gate", "shape_term", "reward_tau"}
    )

    def as_row(self) -> dict[str, object]:
        """Return the persisted flat row; payload text is stored separately."""
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name != self.PAYLOAD_FIELD
        }

    @classmethod
    def from_row(cls, row: Any) -> HealthRolloutAudit:
        """Validate the exact v2 field contract before constructing a record."""
        if not isinstance(row, dict):
            raise ValueError("health audit row must be a JSON object")
        expected = {
            field.name for field in fields(cls) if field.name != cls.PAYLOAD_FIELD
        }
        actual = set(row)
        missing = expected - actual
        if missing - cls.OPTIONAL_ROW_FIELDS or actual - expected:
            unknown = sorted(actual - expected)
            raise ValueError(
                f"health audit schema mismatch; "
                f"missing={sorted(missing - cls.OPTIONAL_ROW_FIELDS)}, "
                f"unknown={unknown}"
            )
        if row["schema_version"] not in (1, HEALTH_AUDIT_SCHEMA_VERSION):
            raise ValueError(
                f"unsupported health audit schema_version: {row['schema_version']!r}"
            )
        if row["schema_version"] == 1 and "attempt_id" in row:
            raise ValueError("schema v1 health audit rows cannot have attempt_id")
        return cls(**row)


class HealthAuditSink(Protocol):
    """Append-only boundary used by the health runner."""

    def append(self, step: int, audit: HealthRolloutAudit) -> None:
        """Persist one completed rollout fact or raise a visible error."""


class HealthAuditFactory:
    """Compose generation, reward, and identity facts into one audit DTO.

    The reward tau is read from the entry factory that produced the reward, so
    the row records the gate width the run actually scored with. Paper runs do
    not use tau, so they record ``None``.
    """

    def __init__(
        self,
        answer_extractor: AnswerExtractor | None = None,
        entry_factory: RewardEntryFactory | None = None,
    ) -> None:
        self.answer_extractor = answer_extractor or AnswerExtractor()
        self.entry_factory = entry_factory or RewardEntryFactory()

    def build(
        self,
        step: int,
        entry: Any,
        rollout_index: int,
        result: Any,
        reward: Any,
        run_name: str,
        source_revision: str,
        attempt_id: str,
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
            scoring_weight_step=(scoring.weight_step if scoring is not None else None),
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
                and scoring.parse_status.value in {"reasked_success", "failed"}
            ),
            answer_reask_used=False,
            candidate_answer=self.answer_extractor.last_answer(record.solve_segment),
            gold_answer_ref=gold.ref,
            gold_answer_hash=gold.ref.removeprefix("sha256:"),
            format_valid=bool(diagnostic.format),
            outcome_train=diagnostic.outcome,
            confidence_initial=(
                scoring.confidence_initial if scoring is not None else None
            ),
            confidence_scored=(scoring.confidence if scoring is not None else None),
            confidence_final=diagnostic.confidence,
            parse_status=diagnostic.parse_status.value,
            scoring_parse_status=(
                scoring.parse_status.value
                if scoring is not None
                else result.recording.parse_status
            ),
            brier_term=diagnostic.brier_term,
            reward_shape=diagnostic.reward_shape,
            gate=diagnostic.gate,
            shape_term=diagnostic.shape_term,
            reward_tau=(
                self.entry_factory.configured_tau()
                if diagnostic.reward_shape == RewardShapeKind.BIMODAL.value
                else None
            ),
            reward=reward.reward,
            error_type=result.error_type,
            error_stage=result.error_stage,
            error_message=result.error,
            attempt_id=attempt_id,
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
        attempt_id: str,
        sink: HealthAuditSink,
        factory: HealthAuditFactory,
    ) -> None:
        self.step = int(step)
        self.rollouts_per_question = int(rollouts_per_question)
        self.run_name = run_name
        self.source_revision = source_revision
        self.attempt_id = attempt_id
        self.sink = sink
        self.factory = factory
        self.entries = {entry.slice_index: entry for entry in entries}
        self.pending: dict[int, dict[int, Any]] = {
            entry.slice_index: {} for entry in entries
        }
        self.rewards: dict[str, Any] = {}
        self.audits: dict[str, HealthRolloutAudit] = {}
        self.audit_errors: list[dict[str, str]] = []
        self.write_errors: dict[str, dict[str, str]] = {}
        self.logged_failures = 0

    def append(self, entry: Any, rollout_index: int, result: Any) -> None:
        """Score and append a group once all its original rollouts exist."""
        group = self.pending[entry.slice_index]
        group[rollout_index] = result
        independent = self._independent_confidence(result)
        if len(group) < self.rollouts_per_question and independent is None:
            return
        scoring_records = (
            [result]
            if independent is not None and len(group) < self.rollouts_per_question
            else [group[index] for index in sorted(group)]
        )
        recordings = {
            item.record.rollout_id: item.recording for item in scoring_records
        }
        batch = (
            RewardEntryFactory()
            .create(
                ConfidenceSource.SCORING_SEGMENT,
                RecordedScorer(recordings),
            )
            .score_batch([item.record for item in scoring_records])
        )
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
                self.attempt_id,
            )
            try:
                self.sink.append(self.step, audit)
            except Exception as error:
                # One failed row must not discard the rest of its group.
                self.write_errors[item.record.rollout_id] = {
                    "rollout_id": item.record.rollout_id,
                    "error": f"{type(error).__name__}: {error}",
                }
                self._log_write_failure("append", item.record.rollout_id)
            else:
                self.audits[item.record.rollout_id] = audit

    def flush(self) -> None:
        """Retry every missing row and report only rows still absent."""
        if self.sink is None:
            return
        self.write_errors = {}
        self.audit_errors = []
        for entry in self.entries.values():
            for index in range(self.rollouts_per_question):
                result = self.pending.get(entry.slice_index, {}).get(index)
                if result is None:
                    continue
                rollout_id = result.record.rollout_id
                if rollout_id in self.audits:
                    continue
                reward = self.rewards.get(rollout_id)
                if reward is None:
                    continue
                try:
                    audit = self.factory.build(
                        self.step,
                        entry,
                        index,
                        result,
                        reward,
                        self.run_name,
                        self.source_revision,
                        self.attempt_id,
                    )
                    self.sink.append(self.step, audit)
                except Exception as error:
                    self.write_errors[rollout_id] = {
                        "rollout_id": rollout_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    self._log_write_failure("retry", rollout_id)
                else:
                    self.audits[rollout_id] = audit
        self.audit_errors = list(self.write_errors.values())

    def _log_write_failure(self, operation: str, rollout_id: str) -> None:
        """Bound traceback volume when the audit volume stays unavailable."""
        self.logged_failures += 1
        if self.logged_failures <= 10 or self.logged_failures % 1000 == 0:
            LOGGER.exception(
                "health audit %s failed for %s (cumulative failures=%d)",
                operation,
                rollout_id,
                self.logged_failures,
            )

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
        self.broken_reason: str | None = None
        self.append_lock = threading.Lock()
        self.jsonl = JsonlSnapshot()
        self.torn_final_lines: list[str] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for line_number, row in self.jsonl.iter_rows(self.payload_path):
            if isinstance(row, _TornLine):
                continue
            try:
                self.known_payloads.add(str(row["ref"]))
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"{self.payload_path}:{line_number}: missing payload ref"
                ) from error
        for path in (self.payload_path, self.records_path):
            self.torn_final_lines.extend(self.jsonl.repair_for_append(path))

    def append(self, step: int, audit: HealthRolloutAudit) -> None:
        """Write payloads before their record; never swallow an I/O error."""
        if int(step) != audit.health_step:
            raise ValueError("health audit append step does not match record")
        with self.append_lock:
            if self.broken_reason is not None:
                raise OSError(self.broken_reason)
            offsets = {
                path: path.stat().st_size if path.is_file() else 0
                for path in (self.payload_path, self.records_path)
            }
            pending = {
                payload.ref
                for payload in audit.payloads
                if payload.ref not in self.known_payloads
            }
            written: set[str] = set()
            try:
                with self.payload_path.open("a", encoding="utf-8") as handle:
                    for payload in audit.payloads:
                        if payload.ref not in pending or payload.ref in written:
                            continue
                        handle.write(
                            json.dumps(payload.as_row(), ensure_ascii=False) + "\n"
                        )
                        written.add(payload.ref)
                    handle.flush()
                with self.records_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(audit.as_row(), ensure_ascii=False) + "\n")
                    handle.flush()
            except Exception:
                rollback_errors = []
                for path, offset in offsets.items():
                    try:
                        if path.is_file():
                            with path.open("r+b") as handle:
                                handle.truncate(offset)
                    except Exception as error:  # noqa: BLE001 - preserve cause
                        rollback_errors.append(f"{path.name}: {error}")
                if rollback_errors:
                    self.broken_reason = (
                        "health audit writer cannot continue because rollback "
                        "failed: " + "; ".join(rollback_errors)
                    )
                    LOGGER.error(self.broken_reason)
                raise
            self.known_payloads.update(pending)


class HealthAuditReader:
    """Read a v2 record snapshot and verify referenced UTF-8 payloads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.payload_path = self.path.with_name("health_payloads.jsonl")
        self.payload_cache: dict[str, str] = {}
        self.payload_signature: tuple[int, int] | None = None
        self.jsonl = JsonlSnapshot()
        self.torn_final_lines: list[str] = []

    def select_attempt(
        self, step: int, attempt_id: str | None = None
    ) -> list[HealthRolloutAudit]:
        """Select one explicit or latest complete attempt, never merge identities."""
        candidates = self.read(step=step)
        if attempt_id is not None:
            selected = [record for record in candidates if record.attempt_id == attempt_id]
            if not selected:
                raise ValueError(
                    f"missing health audit attempt {attempt_id!r} for step {step}"
                )
            return selected
        counts: dict[str, int] = {}
        for record in candidates:
            counts[record.attempt_id] = counts.get(record.attempt_id, 0) + 1
        metrics = self.path.with_name("health_metrics.jsonl")
        rows, _ = self.jsonl.read(metrics) if metrics.is_file() else ([], [])
        aggregates = [
            row for _, row in rows
            if isinstance(row, dict) and row.get("step") == int(step)
        ]
        if not aggregates:
            if not counts:
                return []
            if not metrics.is_file() and len(counts) == 1:
                # A standalone audit export has no aggregate selection metadata.
                return candidates
            raise ValueError(
                f"no complete aggregate health attempt for step {step}; "
                "an explicit --attempt-id selects saved audit rows for diagnosis"
            )
        selected, _ = HealthAttemptSelection().select(
            aggregates, counts, attempt_id
        )
        selected_attempt = str(
            selected.get("attempt_id", LEGACY_ATTEMPT_ID)
        )
        return [
            record for record in candidates if record.attempt_id == selected_attempt
        ]

    def _record_torn(self, lines: list[str]) -> None:
        self.torn_final_lines = list(dict.fromkeys(self.torn_final_lines + lines))

    def read(
        self, step: int | None = None, attempt_id: str | None = None
    ) -> list[HealthRolloutAudit]:
        """Return records in stable step/slice/rollout order."""
        rows, torn = self.jsonl.read(self.path)
        self._record_torn(torn)
        records = []
        for line_number, row in rows:
            try:
                record = HealthRolloutAudit.from_row(row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{self.path}:{line_number}: {error}") from error
            if step is not None and record.health_step != step:
                continue
            if attempt_id is not None and record.attempt_id != attempt_id:
                continue
            records.append(record)
        return sorted(
            records,
            key=lambda record: (
                record.health_step,
                record.slice_index,
                record.rollout_index,
            ),
        )

    def attempt_selection_status(
        self, step: int, attempt_id: str, record_count: int
    ) -> dict[str, object]:
        """Describe whether an explicit attempt also has a complete aggregate."""
        status: dict[str, object] = {
            "mode": "explicit",
            "attempt_id": attempt_id,
            "record_count": int(record_count),
            "complete_aggregate": False,
            "reason": None,
        }
        metrics = self.path.with_name("health_metrics.jsonl")
        if not metrics.is_file():
            status["reason"] = "health_metrics.jsonl is absent"
            return status
        rows, _ = self.jsonl.read(metrics)
        aggregates = [
            row
            for _, row in rows
            if isinstance(row, dict) and row.get("step") == int(step)
        ]
        if not aggregates:
            status["reason"] = f"no aggregate health row for step {step}"
            return status
        try:
            selected, _ = HealthAttemptSelection().select(
                aggregates,
                {attempt_id: int(record_count)},
                attempt_id,
            )
        except ValueError as error:
            status["reason"] = str(error)
            return status
        status["complete_aggregate"] = True
        status["aggregate_attempt_id"] = (
            HealthAttemptSelection().identify(selected)
        )
        return status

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
        rows, torn = self.jsonl.read(self.payload_path)
        self._record_torn(torn)
        for line_number, row in rows:
            if not isinstance(row, dict):
                raise ValueError(  # noqa: TRY004 - reader uses ValueError for artifacts
                    f"{self.payload_path}:{line_number}: expected object"
                )
            try:
                ref = str(row["ref"])
                text = str(row["text"])
            except KeyError as error:
                raise ValueError(
                    f"{self.payload_path}:{line_number}: missing {error.args[0]}"
                ) from error
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if ref != f"sha256:{digest}":
                raise ValueError(
                    f"{self.payload_path}:{line_number}: payload hash mismatch"
                )
            previous = payloads.get(ref)
            if previous is not None and previous != text:
                raise ValueError(f"conflicting health payload: {ref}")
            payloads[ref] = text
        self.payload_cache = payloads
        self.payload_signature = signature
        return payloads
