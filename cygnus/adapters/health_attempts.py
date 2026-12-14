"""Select one saved health attempt from metrics and optional audit JSONL files.

Saved artifacts stay append-only. A retry can therefore leave records from
more than one attempt in both files. This service composes the pure
``HealthAttemptSelection`` policy with the file readers so callers receive the
selected aggregate, discarded attempts, matching audit rows, and report issues
through one interface.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.health_audit import HealthRolloutAudit, JsonlSnapshot
from cygnus.health.attempts import HealthAttemptSelection


@dataclass(frozen=True)
class SelectedHealthAttempt:
    """One selected attempt with discarded attempts, audits, and report issues."""

    aggregate: Mapping[str, Any] | None
    discarded: tuple[dict[str, object], ...]
    audits: tuple[HealthRolloutAudit, ...]
    issues: tuple[dict[str, Any], ...]


class HealthAttemptSelectionService:
    """Select a complete attempt from saved health metrics and audit rows."""

    def __init__(
        self,
        selection: HealthAttemptSelection | None = None,
        jsonl: JsonlSnapshot | None = None,
    ) -> None:
        self.selection = selection or HealthAttemptSelection()
        self.jsonl = jsonl or JsonlSnapshot()
        self.torn_final_lines: list[str] = []

    def select(
        self,
        step: int,
        metrics_path: str | Path | None,
        audit_path: str | Path | None = None,
        attempt_id: str | None = None,
        allow_aggregate_only: bool = False,
        allow_audit_errors: bool = False,
    ) -> SelectedHealthAttempt:
        step = int(step)
        self.torn_final_lines = []
        candidates = (
            self._audits(Path(audit_path), step)
            if audit_path is not None
            else ()
        )
        counts = self._counts(candidates)
        metrics = Path(metrics_path) if metrics_path is not None else None
        if metrics is not None:
            aggregates, metrics_exists = self._aggregates(metrics, step)
        else:
            aggregates, metrics_exists = (), False
        if metrics is None or (not metrics_exists and audit_path is not None):
            return self._standalone(step, candidates, counts, attempt_id)
        if attempt_id is not None:
            return self._explicit(
                step,
                aggregates,
                candidates,
                counts,
                audit_requested=audit_path is not None,
                attempt_id=attempt_id,
                allow_aggregate_only=allow_aggregate_only,
                allow_audit_errors=allow_audit_errors,
            )
        if not aggregates:
            if audit_path is not None and counts:
                return self._failure(
                    step,
                    f"no complete aggregate health attempt for step {step}; "
                    "an explicit --attempt-id selects saved audit rows "
                    "for diagnosis",
                )
            return self._failure(
                step, f"missing aggregate health row for step {step}"
            )
        try:
            selected, discarded = self.selection.select(
                aggregates,
                counts,
                attempt_id,
                allow_aggregate_only=allow_aggregate_only,
                allow_audit_errors=allow_audit_errors,
            )
        except ValueError as error:
            return self._failure(step, str(error))
        return self._selected(step, selected, tuple(discarded), candidates)

    def _standalone(
        self,
        step: int,
        candidates: tuple[HealthRolloutAudit, ...],
        counts: dict[str, int],
        attempt_id: str | None,
    ) -> SelectedHealthAttempt:
        if attempt_id is not None:
            matching = tuple(
                audit for audit in candidates if audit.attempt_id == attempt_id
            )
            if not matching:
                return self._failure(
                    step,
                    f"missing health audit attempt {attempt_id!r} for step {step}",
                )
            return SelectedHealthAttempt(None, (), matching, ())
        if not counts:
            return SelectedHealthAttempt(None, (), (), ())
        if len(counts) == 1:
            return SelectedHealthAttempt(None, (), tuple(candidates), ())
        return self._failure(
            step,
            f"no complete aggregate health attempt for step {step}; "
            "an explicit --attempt-id selects saved audit rows for diagnosis",
        )

    def _explicit(
        self,
        step: int,
        aggregates: tuple[Mapping[str, Any], ...],
        candidates: tuple[HealthRolloutAudit, ...],
        counts: dict[str, int],
        *,
        audit_requested: bool,
        attempt_id: str,
        allow_aggregate_only: bool,
        allow_audit_errors: bool,
    ) -> SelectedHealthAttempt:
        matching = tuple(
            audit for audit in candidates if audit.attempt_id == attempt_id
        )
        if audit_requested and not matching:
            return self._failure(
                step,
                f"missing health audit attempt {attempt_id!r} for step {step}",
            )
        if not aggregates:
            detail = f"missing aggregate health row for step {step}"
            if audit_requested:
                return SelectedHealthAttempt(
                    None, (), matching, self._selection_issues(step, detail)
                )
            return self._failure(step, detail)
        try:
            selected, discarded = self.selection.select(
                aggregates,
                counts,
                attempt_id,
                allow_aggregate_only=allow_aggregate_only,
                allow_audit_errors=allow_audit_errors,
            )
        except ValueError as error:
            if audit_requested:
                return SelectedHealthAttempt(
                    None, (), matching, self._selection_issues(step, str(error))
                )
            return self._failure(step, str(error))
        return self._selected(step, selected, tuple(discarded), candidates)

    def _selected(
        self,
        step: int,
        selected: Mapping[str, Any],
        discarded: tuple[dict[str, object], ...],
        candidates: tuple[HealthRolloutAudit, ...],
    ) -> SelectedHealthAttempt:
        selected_attempt = self.selection.identify(selected)
        audits = tuple(
            audit for audit in candidates if audit.attempt_id == selected_attempt
        )
        return SelectedHealthAttempt(
            aggregate=selected,
            discarded=tuple(discarded),
            audits=audits,
            issues=self._issues(step, selected, discarded),
        )

    def _issues(
        self,
        step: int,
        selected: Mapping[str, Any],
        discarded: tuple[dict[str, object], ...],
    ) -> tuple[dict[str, Any], ...]:
        issues: list[dict[str, Any]] = []
        data = selected.get("data") or {}
        if isinstance(data, Mapping) and data.get("health/audit_error"):
            issues.append(
                {
                    "step": step,
                    "attempt_id": self.selection.identify(selected),
                    "kind": "audit_error",
                    "detail": str(data["health/audit_error"]),
                }
            )
        issues.extend(
            {
                "step": step,
                "attempt_id": item["attempt_id"],
                "kind": "discarded_attempt",
                "detail": str(item["reason"]),
            }
            for item in discarded
        )
        return tuple(issues)

    def _failure(self, step: int, detail: str) -> SelectedHealthAttempt:
        return SelectedHealthAttempt(
            None, (), (), self._selection_issues(step, detail)
        )

    @staticmethod
    def _selection_issues(
        step: int, detail: str
    ) -> tuple[dict[str, Any], ...]:
        return (
            {
                "step": step,
                "attempt_id": None,
                "kind": "selection_error",
                "detail": detail,
            },
        )

    def _aggregates(
        self, path: Path, step: int
    ) -> tuple[tuple[Mapping[str, Any], ...], bool]:
        if not path.is_file():
            return (), False
        rows, torn = self.jsonl.read(path)
        self.torn_final_lines.extend(torn)
        return (
            tuple(
                row
                for _, row in rows
                if isinstance(row, dict) and row.get("step") == step
            ),
            True,
        )

    def _audits(
        self, path: Path, step: int
    ) -> tuple[HealthRolloutAudit, ...]:
        rows, torn = self.jsonl.read(path)
        self.torn_final_lines.extend(torn)
        records = []
        for line_number, row in rows:
            try:
                record = HealthRolloutAudit.from_row(row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if record.health_step != step:
                continue
            records.append(record)
        return tuple(
            sorted(
                records,
                key=lambda record: (
                    record.health_step,
                    record.slice_index,
                    record.rollout_index,
                ),
            )
        )

    @staticmethod
    def _counts(
        audits: tuple[HealthRolloutAudit, ...],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for audit in audits:
            counts[audit.attempt_id] = counts.get(audit.attempt_id, 0) + 1
        return counts
