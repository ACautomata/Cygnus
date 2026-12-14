"""Select one saved health attempt from metrics and optional audit JSONL files.

Saved artifacts stay append-only. A retry can therefore leave records from
more than one attempt in both files. This service composes the pure
``HealthAttemptSelection`` policy with the file readers so callers receive the
selected aggregate, discarded attempts, matching audit rows, and report issues
through one interface.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.health_records import HealthRolloutAudit, JsonlSnapshot
from cygnus.health.attempts import LEGACY_ATTEMPT_ID, HealthAttemptSelection


@dataclass(frozen=True)
class SelectedHealthAttempt:
    """One selected attempt with discarded attempts, audits, and report issues."""

    aggregate: Mapping[str, Any] | None
    discarded: tuple[dict[str, object], ...]
    audits: tuple[HealthRolloutAudit, ...]
    issues: tuple[dict[str, Any], ...]
    selected_attempt_id: str | None = None
    torn_final_lines: tuple[str, ...] = ()


class HealthAttemptSelectionService:
    """Select a complete attempt from saved health metrics and audit rows.

    Per-call results travel on ``SelectedHealthAttempt``; the service keeps no
    cross-call mutable selection state.
    """

    def __init__(
        self,
        selection: HealthAttemptSelection | None = None,
        jsonl: JsonlSnapshot | None = None,
    ) -> None:
        self.selection = selection or HealthAttemptSelection()
        self.jsonl = jsonl or JsonlSnapshot()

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
        torn: list[str] = []
        if audit_path is not None:
            candidates, audit_torn = self._audits(Path(audit_path), step)
            torn.extend(audit_torn)
        else:
            candidates = ()
        counts = self._counts(candidates)
        metrics = Path(metrics_path) if metrics_path is not None else None
        if metrics is not None:
            aggregates, metrics_exists, metrics_torn = self._aggregates(metrics, step)
            torn.extend(metrics_torn)
        else:
            aggregates, metrics_exists = (), False
        torn_lines = tuple(torn)
        if metrics is None or (not metrics_exists and audit_path is not None):
            return self._standalone(
                step, candidates, counts, attempt_id, torn_lines
            )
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
                torn_lines=torn_lines,
            )
        if not aggregates:
            if audit_path is not None and counts:
                return self._failure(
                    step,
                    f"no complete aggregate health attempt for step {step}; "
                    "an explicit --attempt-id selects saved audit rows "
                    "for diagnosis",
                    torn_lines=torn_lines,
                )
            if audit_path is not None:
                return SelectedHealthAttempt(
                    None, (), (), (), torn_final_lines=torn_lines
                )
            return self._failure(
                step,
                f"missing aggregate health row for step {step}",
                torn_lines=torn_lines,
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
            return self._failure(step, str(error), torn_lines=torn_lines)
        return self._selected_result(
            step,
            selected,
            tuple(discarded),
            candidates,
            torn_lines=torn_lines,
        )

    def select_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        allow_audit_errors: bool = False,
    ) -> dict[int, SelectedHealthAttempt]:
        """Select each recorded health step once and report its issues."""
        by_step: dict[int, list[Mapping[str, Any]]] = {}
        for record in records:
            if record.get("step") is not None:
                by_step.setdefault(int(record["step"]), []).append(record)
        selected: dict[int, SelectedHealthAttempt] = {}
        for step, attempts in by_step.items():
            try:
                row, discarded = self.selection.select(
                    attempts, allow_audit_errors=allow_audit_errors
                )
            except ValueError as error:
                selected[step] = self._failure(step, str(error))
                continue
            selected[step] = SelectedHealthAttempt(
                aggregate=row,
                discarded=tuple(discarded),
                audits=(),
                issues=self._issues(step, row, tuple(discarded)),
            )
        return selected

    def report_issues(
        self,
        selected: Mapping[int, SelectedHealthAttempt],
    ) -> tuple[dict[str, Any], ...]:
        """Flatten per-step selection issues in step order for report output."""
        return tuple(
            issue
            for item in selected.values()
            for issue in item.issues
        )

    def select_with_audits(
        self,
        step: int,
        metrics_path: str | Path,
        audits: Sequence[HealthRolloutAudit] = (),
        attempt_id: str | None = None,
        allow_aggregate_only: bool = False,
        allow_audit_errors: bool = False,
    ) -> SelectedHealthAttempt:
        """Select one step from metrics and already-loaded matching audits."""
        step = int(step)
        path = Path(metrics_path)
        aggregates, _, torn_lines = self._aggregates(path, step)
        if not aggregates:
            return self._failure(
                step,
                f"missing aggregate health row for step {step}",
                torn_lines=torn_lines,
            )
        audit_rows = tuple(audits)
        counts = self._counts(audit_rows)
        try:
            selected, discarded = self.selection.select(
                aggregates,
                counts,
                attempt_id,
                allow_aggregate_only=allow_aggregate_only,
                allow_audit_errors=allow_audit_errors,
            )
        except ValueError as error:
            return self._failure(step, str(error), torn_lines=torn_lines)
        discarded_items = list(discarded)
        if audit_rows:
            excluded = {item["attempt_id"] for item in discarded_items}
            eligible = [
                audit for audit in audit_rows if audit.attempt_id not in excluded
            ]
            if attempt_id is not None:
                eligible = list(self._matching_audits(audit_rows, attempt_id))
            if eligible:
                attempts = {audit.attempt_id for audit in eligible}
                if len(attempts) != 1:
                    return self._failure(
                        step,
                        "aggregate attempt has no unique matching audit attempt: "
                        f"{attempts}",
                        torn_lines=torn_lines,
                    )
                selected_attempt = eligible[-1].attempt_id
            else:
                selected_attempt = LEGACY_ATTEMPT_ID
            discarded_items = self._append_unselected(
                discarded_items, counts, selected_attempt
            )
        else:
            selected_attempt = attempt_id or self.selection.identify(selected)
        return self._selected_result(
            step,
            selected,
            tuple(discarded_items),
            audit_rows,
            selected_attempt=selected_attempt,
            torn_lines=torn_lines,
        )

    def explicit_selection_status(
        self,
        step: int,
        metrics_path: str | Path,
        attempt_id: str,
        record_count: int,
    ) -> dict[str, object]:
        """Describe whether an explicit attempt also has a complete aggregate."""
        status: dict[str, object] = {
            "mode": "explicit",
            "attempt_id": attempt_id,
            "record_count": int(record_count),
            "complete_aggregate": False,
            "reason": None,
        }
        metrics = Path(metrics_path)
        aggregates, exists, _ = self._aggregates(metrics, int(step))
        if not exists:
            status["reason"] = "health_metrics.jsonl is absent"
            return status
        if not aggregates:
            status["reason"] = f"no aggregate health row for step {step}"
            return status
        try:
            selected, _ = self.selection.select(
                aggregates,
                {attempt_id: int(record_count)},
                attempt_id,
            )
        except ValueError as error:
            status["reason"] = str(error)
            return status
        status["complete_aggregate"] = True
        status["aggregate_attempt_id"] = self.selection.identify(selected)
        return status

    def _standalone(
        self,
        step: int,
        candidates: tuple[HealthRolloutAudit, ...],
        counts: dict[str, int],
        attempt_id: str | None,
        torn_lines: tuple[str, ...],
    ) -> SelectedHealthAttempt:
        if attempt_id is not None:
            matching = self._matching_audits(candidates, attempt_id)
            if not matching:
                return self._failure(
                    step,
                    f"missing health audit attempt {attempt_id!r} for step {step}",
                    torn_lines=torn_lines,
                )
            return SelectedHealthAttempt(
                None,
                (),
                matching,
                (),
                selected_attempt_id=attempt_id,
                torn_final_lines=torn_lines,
            )
        if not counts:
            return SelectedHealthAttempt(
                None, (), (), (), torn_final_lines=torn_lines
            )
        if len(counts) == 1:
            return SelectedHealthAttempt(
                None,
                (),
                tuple(candidates),
                (),
                selected_attempt_id=next(iter(counts)),
                torn_final_lines=torn_lines,
            )
        return self._failure(
            step,
            f"no complete aggregate health attempt for step {step}; "
            "an explicit --attempt-id selects saved audit rows for diagnosis",
            torn_lines=torn_lines,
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
        torn_lines: tuple[str, ...],
    ) -> SelectedHealthAttempt:
        matching = self._matching_audits(candidates, attempt_id)
        if audit_requested and not matching:
            return self._failure(
                step,
                f"missing health audit attempt {attempt_id!r} for step {step}",
                torn_lines=torn_lines,
            )
        if not aggregates:
            detail = f"missing aggregate health row for step {step}"
            if audit_requested:
                return SelectedHealthAttempt(
                    None,
                    (),
                    matching,
                    self._selection_issues(step, detail),
                    selected_attempt_id=attempt_id,
                    torn_final_lines=torn_lines,
                )
            return self._failure(step, detail, torn_lines=torn_lines)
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
                    None,
                    (),
                    matching,
                    self._selection_issues(step, str(error)),
                    selected_attempt_id=attempt_id,
                    torn_final_lines=torn_lines,
                )
            return self._failure(step, str(error), torn_lines=torn_lines)
        return self._selected_result(
            step,
            selected,
            tuple(discarded),
            candidates,
            torn_lines=torn_lines,
        )

    def _selected_result(
        self,
        step: int,
        selected: Mapping[str, Any],
        discarded: tuple[dict[str, object], ...],
        candidates: Sequence[HealthRolloutAudit],
        *,
        selected_attempt: str | None = None,
        torn_lines: tuple[str, ...] = (),
    ) -> SelectedHealthAttempt:
        attempt = (
            self.selection.identify(selected)
            if selected_attempt is None
            else selected_attempt
        )
        return SelectedHealthAttempt(
            aggregate=selected,
            discarded=tuple(discarded),
            audits=self._matching_audits(candidates, attempt),
            issues=self._issues(step, selected, tuple(discarded)),
            selected_attempt_id=attempt,
            torn_final_lines=torn_lines,
        )

    @staticmethod
    def _matching_audits(
        audits: Sequence[HealthRolloutAudit], attempt_id: str | None
    ) -> tuple[HealthRolloutAudit, ...]:
        return tuple(audit for audit in audits if audit.attempt_id == attempt_id)

    @staticmethod
    def _append_unselected(
        discarded: Sequence[dict[str, object]],
        counts: Mapping[str, int],
        selected_attempt: str,
    ) -> list[dict[str, object]]:
        items = list(discarded)
        for attempt, count in counts.items():
            if attempt != selected_attempt and not any(
                item["attempt_id"] == attempt for item in items
            ):
                items.append(
                    {
                        "attempt_id": attempt,
                        "record_count": count,
                        "reason": "not selected",
                    }
                )
        return items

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

    def _failure(
        self,
        step: int,
        detail: str,
        *,
        torn_lines: tuple[str, ...] = (),
    ) -> SelectedHealthAttempt:
        return SelectedHealthAttempt(
            None,
            (),
            (),
            self._selection_issues(step, detail),
            torn_final_lines=torn_lines,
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
    ) -> tuple[tuple[Mapping[str, Any], ...], bool, tuple[str, ...]]:
        if not path.is_file():
            return (), False, ()
        rows, torn = self.jsonl.read(path)
        return (
            tuple(
                row
                for _, row in rows
                if isinstance(row, dict) and row.get("step") == step
            ),
            True,
            tuple(torn),
        )

    def _audits(
        self, path: Path, step: int
    ) -> tuple[tuple[HealthRolloutAudit, ...], tuple[str, ...]]:
        rows, torn = self.jsonl.read(path)
        records = []
        for line_number, row in rows:
            try:
                record = HealthRolloutAudit.from_row(row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if record.health_step != step:
                continue
            records.append(record)
        return (
            tuple(
                sorted(
                    records,
                    key=lambda record: (
                        record.health_step,
                        record.slice_index,
                        record.rollout_index,
                    ),
                )
            ),
            tuple(torn),
        )

    @staticmethod
    def _counts(
        audits: tuple[HealthRolloutAudit, ...],
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for audit in audits:
            counts[audit.attempt_id] = counts.get(audit.attempt_id, 0) + 1
        return counts
