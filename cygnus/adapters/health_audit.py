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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cygnus.adapters.health_attempts import HealthAttemptSelectionService
from cygnus.adapters.health_records import (
    HEALTH_AUDIT_SCHEMA_VERSION,
    HealthAuditPayload,
    HealthRolloutAudit,
    JsonlSnapshot,
    TornJsonlLine,
)
from cygnus.adapters.reward_entry import (
    RecordedReplayPolicy,
    RewardEntryFactory,
)
from cygnus.reward.model import ConfidenceSource, RolloutRecord
from cygnus.reward.recorded import RecordedBatchScoring
from cygnus.reward.rules import AnswerExtractor

LOGGER = logging.getLogger("cygnus.health.audit")


class HealthAuditSink(Protocol):
    """Append-only boundary used by the health runner."""

    def append(self, step: int, audit: HealthRolloutAudit) -> None:
        """Persist one completed rollout fact or raise a visible error."""


class HealthAuditFactory:
    """Compose generation, reward, and identity facts into one audit DTO.

    The reward tau is read from the kernel diagnostic that produced the
    reward, so the row records the gate width the run actually scored with even
    when the caller passed it explicitly instead of setting
    ``CYGNUS_REWARD_TAU``. Paper runs do not use tau, so they record ``None``.
    """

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
            reward_tau=diagnostic.reward_tau,
            reward=reward.reward,
            error_type=result.error_type,
            error_stage=result.error_stage,
            error_message=result.error,
            attempt_id=attempt_id,
            payloads=payloads,
        )


@dataclass(frozen=True)
class HealthAuditRun:
    step: int
    rollouts_per_question: int
    run_name: str
    source_revision: str
    attempt_id: str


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
        self.run = HealthAuditRun(
            int(step), int(rollouts_per_question), run_name, source_revision, attempt_id
        )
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
        if len(group) < self.run.rollouts_per_question and independent is None:
            return
        scoring_records = (
            [result]
            if independent is not None and len(group) < self.run.rollouts_per_question
            else [group[index] for index in sorted(group)]
        )
        recordings = {
            item.record.rollout_id: item.recording for item in scoring_records
        }
        factory = RewardEntryFactory()
        config = factory.config(ConfidenceSource.SCORING_SEGMENT)
        batch = RecordedBatchScoring(
            config,
            policy=RecordedReplayPolicy().for_factory(factory, config),
        ).score(
            [item.record for item in scoring_records],
            recordings,
        )
        for item, reward in zip(scoring_records, batch.entries):
            self.rewards[item.record.rollout_id] = reward
        if len(group) < self.run.rollouts_per_question:
            completed = [(rollout_index, result)]
        else:
            completed = [
                (index, group[index])
                for index in sorted(group)
                if group[index].record.rollout_id not in self.audits
            ]
        for index, item in completed:
            audit = self.factory.build(
                self.run.step,
                entry,
                index,
                item,
                self.reward_for(item),
                self.run.run_name,
                self.run.source_revision,
                self.run.attempt_id,
            )
            try:
                self.sink.append(self.run.step, audit)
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
            for index in range(self.run.rollouts_per_question):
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
                        self.run.step,
                        entry,
                        index,
                        result,
                        reward,
                        self.run.run_name,
                        self.run.source_revision,
                        self.run.attempt_id,
                    )
                    self.sink.append(self.run.step, audit)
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
            if isinstance(row, TornJsonlLine):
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
        self.selection = HealthAttemptSelectionService()
        self.torn_final_lines: list[str] = []

    def select_attempt(
        self, step: int, attempt_id: str | None = None
    ) -> list[HealthRolloutAudit]:
        """Select one explicit or latest complete attempt, never merge identities."""
        result = self.selection.select(
            step,
            self.path.with_name("health_metrics.jsonl"),
            audit_path=self.path,
            attempt_id=attempt_id,
        )
        # Record only the audit file torn tail; the sibling metrics file is
        # never part of this reader's audit snapshot.
        self._record_torn(
            [
                line
                for line in result.torn_final_lines
                if line.startswith(f"{self.path}:")
            ]
        )
        if attempt_id is not None and result.audits:
            return list(result.audits)
        for issue in result.issues:
            if issue["kind"] == "selection_error":
                raise ValueError(issue["detail"])
        return list(result.audits)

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
        return self.selection.explicit_selection_status(
            step,
            self.path.with_name("health_metrics.jsonl"),
            attempt_id,
            record_count,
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
