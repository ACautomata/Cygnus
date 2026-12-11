"""Offline reconciliation of health audit records and original aggregates.

This adapter reads persisted artifacts only. It never creates a generator,
loads a checkpoint, or contacts a training process. Correctness and rewards
are recomputed through the same ``RewardEntryFactory`` used by the runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cygnus.adapters.health import HealthObservation, HealthReportBuilder
from cygnus.adapters.health_audit import (
    HEALTH_AUDIT_SCHEMA_VERSION,
    LEGACY_ATTEMPT_ID,
    HealthAuditReader,
    HealthRolloutAudit,
    JsonlSnapshot,
)
from cygnus.adapters.verl_reward import (
    RecordedScorer,
    RewardEntryFactory,
    RolloutScoreRecording,
)
from cygnus.reward.model import (
    ConfidenceSource,
    Diagnostic,
    ParseStatus,
)
from cygnus.reward.parse import ConfidenceParser


class HealthEvidenceUnavailable(ValueError):
    """The requested evidence does not exist; aggregates cannot replace it."""


class HealthMetricsReader:
    """Select a complete aggregate attempt without hiding partial retries."""

    def __init__(self) -> None:
        self.jsonl = JsonlSnapshot()
        self.torn_final_lines: list[str] = []

    def read(self, path: str | Path, step: int) -> dict[str, object]:
        rows, _ = self.read_attempt(path, step, {})
        return rows

    def read_attempt(
        self,
        path: str | Path,
        step: int,
        rollout_counts: dict[str, int],
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        path = Path(path)
        rows, self.torn_final_lines = self.jsonl.read(path)
        matches = [row for _, row in rows if row.get("step") == int(step)]
        if not matches:
            raise ValueError(f"missing aggregate health row for step {step}")
        legacy = [row for row in matches if "attempt_id" not in row]
        if legacy:
            if len(matches) != 1:
                raise ValueError(f"duplicate aggregate health row for step {step}")
            return self._complete(matches[0]), []
        discarded = []
        selected = None
        for row in matches:
            attempt = str(row.get("attempt_id", ""))
            if not attempt:
                raise ValueError("health aggregate attempt_id must not be empty")
            if rollout_counts.get(attempt, 0) != self._expected_count(row):
                discarded.append(
                    {
                        "attempt_id": attempt,
                        "record_count": rollout_counts.get(attempt, 0),
                    }
                )
                continue
            if selected is not None:
                discarded.append(
                    {
                        "attempt_id": str(selected["attempt_id"]),
                        "record_count": rollout_counts.get(
                            str(selected["attempt_id"]), 0
                        ),
                    }
                )
            selected = row
        if selected is None:
            if not rollout_counts or LEGACY_ATTEMPT_ID in rollout_counts:
                selected = matches[-1]
            else:
                raise ValueError(
                    f"no complete aggregate health attempt for step {step}"
                )
        return self._complete(selected), discarded

    def _complete(self, row) -> dict[str, object]:
        data = row.get("data")
        if not isinstance(data, dict):
            raise ValueError(  # noqa: TRY004 - preserve public validation error
                "aggregate health row has no data object"
            )
        if data.get("health/error") or data.get("health/audit_error"):
            raise ValueError(
                "health attempt is incomplete: "
                f"{data.get('health/error') or data.get('health/audit_error')}"
            )
        self._expected_count(row)
        return data

    def _expected_count(self, row) -> int:
        data = row.get("data")
        expected = data.get("health/n") if isinstance(data, dict) else None
        if not isinstance(expected, int) or isinstance(expected, bool):
            raise ValueError("aggregate health/n must be an integer")
        return expected


@dataclass(frozen=True)
class HealthReconciliation:
    """Comparison of saved per-rollout evidence with its original aggregate."""

    status: str
    step: int
    schema_version: int
    record_count: int
    recomputed: Any
    differences: dict[str, dict[str, object]]
    unavailable_analyses: tuple[str, ...]
    message: str
    tolerance: float
    attempt_id: str = LEGACY_ATTEMPT_ID
    discarded_attempts: tuple[dict[str, object], ...] = ()
    torn_final_lines: tuple[str, ...] = ()

    def as_row(self) -> dict[str, object]:
        """Return a machine-readable report without losing explicit nulls."""
        return {
            "status": self.status,
            "step": self.step,
            "schema_version": self.schema_version,
            "record_count": self.record_count,
            "recomputed": (
                self.recomputed.as_metrics() if self.recomputed is not None else None
            ),
            "differences": self.differences,
            "unavailable_analyses": list(self.unavailable_analyses),
            "message": self.message,
            "float_tolerance": self.tolerance,
            "attempt_id": self.attempt_id,
            "discarded_attempts": list(self.discarded_attempts),
            "torn_final_lines": list(self.torn_final_lines),
        }


class HealthObservationSource(Protocol):
    """Restored per-rollout observations for the original report builder."""

    def observations(
        self,
        audits: list[HealthRolloutAudit],
        reader: HealthAuditReader,
    ) -> tuple[list[HealthObservation], set[str]]:
        """Return original diagnostics and slice identities."""


class SavedValueComparator:
    """Validate saved/restored scalars with the historical exact semantics."""

    def __init__(self, *, abs_tol: float = 1e-12) -> None:
        self.abs_tol = abs_tol

    def validate(
        self, saved: dict[str, object], restored: dict[str, object], rollout_id: str
    ) -> None:
        for field, saved_value in saved.items():
            restored_value = restored[field]
            if isinstance(saved_value, float) or isinstance(restored_value, float):
                if (
                    saved_value is None
                    or restored_value is None
                    or not math.isclose(
                        float(saved_value),
                        float(restored_value),
                        rel_tol=0.0,
                        abs_tol=self.abs_tol,
                    )
                ):
                    self._reject(field, saved_value, restored_value, rollout_id)
            elif saved_value != restored_value:
                self._reject(field, saved_value, restored_value, rollout_id)

    @staticmethod
    def _reject(field, saved, restored, rollout_id: str) -> None:
        raise ValueError(
            f"mismatch of {field} for {rollout_id}: "
            f"saved={saved!r}, recomputed={restored!r}"
        )


class HealthObservationReader:
    """Replay saved texts through the original reward and calibration seam."""

    def __init__(
        self,
        confidence_parser: ConfidenceParser | None = None,
    ) -> None:
        self.confidence_parser = confidence_parser or ConfidenceParser()
        self.comparator = SavedValueComparator()

    def observations(
        self,
        audits: list[HealthRolloutAudit],
        reader: HealthAuditReader,
    ) -> tuple[list[Any], set[str]]:
        records = [reader.rollout_record(audit) for audit in audits]
        for audit in audits:
            self._validate_scoring(audit, reader)
        recordings = {
            audit.rollout_id: RolloutScoreRecording(
                score_text=reader.read_text(audit.scoring_text_ref),
                reask_text=reader.read_text(audit.reask_text_ref),
                parse_status=audit.scoring_parse_status,
            )
            for audit in audits
        }
        batch = (
            RewardEntryFactory()
            .create(
                ConfidenceSource.SCORING_SEGMENT,
                RecordedScorer(recordings),
            )
            .score_batch(records)
        )
        observations = []
        source_indices = set()
        for audit, reward in zip(audits, batch.entries):
            self._validate_reward(audit, reward.reward, reward.diagnostic)
            observations.append(
                HealthObservation(
                    group_id=f"health:{audit.slice_index}",
                    rollout_id=audit.rollout_id,
                    format=reward.diagnostic.format,
                    outcome=reward.diagnostic.outcome,
                    confidence=reward.diagnostic.confidence,
                    parse_status=reward.diagnostic.parse_status,
                    brier_term=reward.diagnostic.brier_term,
                    reward=reward.reward,
                    answer_length_tokens=audit.solve_token_count,
                )
            )
            source_indices.add(audit.source_index)
        return observations, source_indices

    def _validate_scoring(
        self,
        audit: HealthRolloutAudit,
        reader: HealthAuditReader,
    ) -> None:
        score_text = reader.read_text(audit.scoring_text_ref)
        reask_text = reader.read_text(audit.reask_text_ref)
        initial = self.confidence_parser.parse(score_text)
        if initial is not None:
            scored = initial
            status = ParseStatus.SUCCESS
            reasked = False
        else:
            confidence = self.confidence_parser.parse_reask(reask_text)
            scored = confidence
            status = (
                ParseStatus.REASKED_SUCCESS
                if confidence is not None
                else ParseStatus.FAILED
            )
            reasked = True
        if audit.scoring_parse_status == "missing":
            if score_text or reask_text or audit.reask_used:
                raise ValueError(
                    f"mismatch of missing scoring record for {audit.rollout_id}"
                )
            return
        expected = {
            "confidence_initial": initial,
            "confidence_scored": scored,
            "scoring_parse_status": status.value,
            "reask_used": reasked,
        }
        actual = {
            "confidence_initial": audit.confidence_initial,
            "confidence_scored": audit.confidence_scored,
            "scoring_parse_status": audit.scoring_parse_status,
            "reask_used": audit.reask_used,
        }
        self.comparator.validate(actual, expected, audit.rollout_id)

    def _validate_reward(
        self,
        audit: HealthRolloutAudit,
        reward: float,
        diagnostic: Diagnostic,
    ) -> None:
        expected = {
            "format_valid": int(audit.format_valid),
            "outcome_train": audit.outcome_train,
            "confidence_final": audit.confidence_final,
            "parse_status": audit.parse_status,
            "brier_term": audit.brier_term,
            "reward": audit.reward,
        }
        actual = {
            "format_valid": diagnostic.format,
            "outcome_train": diagnostic.outcome,
            "confidence_final": diagnostic.confidence,
            "parse_status": diagnostic.parse_status.value,
            "brier_term": diagnostic.brier_term,
            "reward": reward,
        }
        self.comparator.validate(expected, actual, audit.rollout_id)


class HealthAggregateComparison:
    """Compare flat metrics with one declared absolute float tolerance."""

    def compare(
        self,
        saved: dict[str, object],
        recomputed: dict[str, object],
        tolerance: float,
    ) -> dict[str, dict[str, object]]:
        differences = {}
        for key, actual in recomputed.items():
            if key not in saved:
                differences[key] = {
                    "kind": "mismatch",
                    "saved": None,
                    "recomputed": actual,
                }
                continue
            expected = saved[key]
            equal = self._equal(expected, actual, tolerance)
            if not equal:
                differences[key] = {
                    "kind": "mismatch",
                    "saved": expected,
                    "recomputed": actual,
                }
        return differences

    def _equal(
        self,
        expected: object,
        actual: object,
        tolerance: float,
    ) -> bool:
        if expected is None or actual is None:
            return expected is actual
        if (
            isinstance(expected, (int, float))
            and isinstance(actual, (int, float))
            and not isinstance(expected, bool)
            and not isinstance(actual, bool)
        ):
            return math.isclose(
                float(expected),
                float(actual),
                rel_tol=0.0,
                abs_tol=tolerance,
            )
        return expected == actual


class HealthAuditReconciler:
    """Recompute original health metrics from immutable saved evidence only."""

    DEFAULT_TOLERANCE = 1e-12
    AGGREGATE_ONLY_ANALYSES = ("per_sample", "ties", "paired", "cluster")

    def __init__(
        self,
        reader: HealthAuditReader | None = None,
        metrics_reader: HealthMetricsReader | None = None,
        observation_reader: HealthObservationSource | None = None,
        comparison: HealthAggregateComparison | None = None,
    ) -> None:
        self.reader = reader
        self.metrics_reader = metrics_reader or HealthMetricsReader()
        self.observation_reader = observation_reader or HealthObservationReader()
        self.comparison = comparison or HealthAggregateComparison()

    def reconcile(
        self,
        audit_path: str | Path,
        metrics_path: str | Path,
        step: int,
        allow_aggregate_only: bool = False,
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> HealthReconciliation:
        """Validate a complete one-step snapshot before calculating metrics."""
        if tolerance < 0.0:
            raise ValueError("health reconciliation tolerance must be >= 0")
        reader = self.reader or HealthAuditReader(audit_path)
        candidates = reader.read(step=int(step))
        counts = self._attempt_counts(candidates)
        if not candidates:
            saved = self.metrics_reader.read(metrics_path, int(step))
            discarded = []
        else:
            saved, discarded = self.metrics_reader.read_attempt(
                metrics_path, int(step), counts
            )
        attempt_id = self._selected_attempt(candidates, discarded)
        if not candidates:
            attempt_id = next(
                (
                    str(item["attempt_id"])
                    for item in reversed(discarded)
                    if item["attempt_id"] != LEGACY_ATTEMPT_ID
                ),
                LEGACY_ATTEMPT_ID,
            )
        audits = [record for record in candidates if record.attempt_id == attempt_id]
        discarded.extend(
            {"attempt_id": attempt, "record_count": count}
            for attempt, count in counts.items()
            if attempt != attempt_id
            and not any(item["attempt_id"] == attempt for item in discarded)
        )
        if not audits:
            message = (
                "aggregate-only history: per-sample evidence is absent; "
                "ties, paired, and cluster analysis cannot be inferred"
            )
            if not allow_aggregate_only:
                raise HealthEvidenceUnavailable(message)
            return HealthReconciliation(
                status="insufficient_evidence",
                step=int(step),
                schema_version=HEALTH_AUDIT_SCHEMA_VERSION,
                record_count=0,
                recomputed=None,
                differences={},
                unavailable_analyses=self.AGGREGATE_ONLY_ANALYSES,
                message=message,
                tolerance=float(tolerance),
                attempt_id=attempt_id,
                discarded_attempts=tuple(discarded),
                torn_final_lines=tuple(
                    dict.fromkeys(
                        reader.torn_final_lines + self.metrics_reader.torn_final_lines
                    )
                ),
            )
        self._validate_identities(audits, int(step))
        self._validate_count(audits, saved)
        observations, source_indices = self.observation_reader.observations(
            audits, reader
        )
        torn_lines = tuple(
            dict.fromkeys(
                reader.torn_final_lines + self.metrics_reader.torn_final_lines
            )
        )
        recomputed = HealthReportBuilder().build(
            observations, group_count=len(source_indices)
        )
        differences = self.comparison.compare(
            saved, recomputed.as_metrics(), float(tolerance)
        )
        if differences:
            mismatches = ", ".join(sorted(differences))
            raise ValueError(
                f"mismatch between audit records and aggregate health: {mismatches}"
            )
        return HealthReconciliation(
            status="matched_with_torn_tail" if torn_lines else "matched",
            step=int(step),
            schema_version=HEALTH_AUDIT_SCHEMA_VERSION,
            record_count=len(audits),
            recomputed=recomputed,
            differences=differences,
            unavailable_analyses=(),
            message="all original aggregate metrics matched within tolerance",
            tolerance=float(tolerance),
            attempt_id=attempt_id,
            discarded_attempts=tuple(discarded),
            torn_final_lines=torn_lines,
        )

    def _attempt_counts(self, audits) -> dict[str, int]:
        counts: dict[str, int] = {}
        for audit in audits:
            counts[audit.attempt_id] = counts.get(audit.attempt_id, 0) + 1
        return counts

    def _selected_attempt(self, audits, discarded) -> str:
        excluded = {item["attempt_id"] for item in discarded}
        candidates = [audit for audit in audits if audit.attempt_id not in excluded]
        if not candidates:
            return LEGACY_ATTEMPT_ID
        attempts = {audit.attempt_id for audit in candidates}
        if len(attempts) != 1:
            raise ValueError(
                f"aggregate attempt has no unique matching audit attempt: {attempts}"
            )
        return candidates[-1].attempt_id

    def _validate_identities(self, audits: list[HealthRolloutAudit], step: int) -> None:
        identities = set()
        questions: dict[int, tuple[str, int]] = {}
        provenance = {(audit.run_name, audit.source_revision) for audit in audits}
        if len(provenance) != 1:
            raise ValueError("mismatch of run identity in audit records")
        for audit in audits:
            identity = (
                audit.run_name,
                audit.health_step,
                audit.slice_index,
                audit.rollout_index,
            )
            if identity in identities:
                raise ValueError(f"duplicate health rollout identity: {identity}")
            identities.add(identity)
            if audit.health_step != int(step):
                raise ValueError("mismatch of health step in audit records")
            expected_rollout_id = f"health-{audit.slice_index}:{audit.rollout_index}"
            if audit.rollout_id != expected_rollout_id:
                raise ValueError(
                    f"mismatch of rollout_id for {identity}: {audit.rollout_id!r}"
                )
            question = (audit.question_hash, audit.source_index)
            previous = questions.setdefault(audit.slice_index, question)
            if previous != question:
                raise ValueError(
                    f"mismatch of question identity at slice {audit.slice_index}"
                )
            if audit.schema_version != HEALTH_AUDIT_SCHEMA_VERSION:
                raise ValueError("mismatch of health audit schema version")

    def _validate_count(
        self,
        audits: list[HealthRolloutAudit],
        saved: dict[str, object],
    ) -> None:
        expected = saved.get("health/n")
        if not isinstance(expected, int) or isinstance(expected, bool):
            raise ValueError(  # noqa: TRY004 - preserve public validation error
                "aggregate health/n must be an integer"
            )
        if len(audits) < expected:
            raise ValueError(
                f"missing health rollout rows: expected {expected}, found {len(audits)}"
            )
        if len(audits) > expected:
            raise ValueError(
                f"unexpected health rollout rows: expected {expected}, "
                f"found {len(audits)}"
            )
