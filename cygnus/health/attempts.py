"""Shared selection of one complete saved health attempt.

The artifacts stay append-only. A retry can therefore leave records from more
than one attempt in both JSONL files. Only a complete aggregate row makes an
attempt eligible for reconciliation and offline analysis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

LEGACY_ATTEMPT_ID = "legacy-unidentified"


class HealthAttemptSelection:
    """File-ordered, complete-aggregate selection without merged identities."""

    def identify(self, aggregate: Mapping[str, Any]) -> str:
        return str(aggregate.get("attempt_id", LEGACY_ATTEMPT_ID))

    def select(
        self,
        aggregates: Sequence[Mapping[str, Any]],
        rollout_counts: Mapping[str, int] | None = None,
        attempt_id: str | None = None,
        allow_aggregate_only: bool = False,
        allow_audit_errors: bool = False,
    ) -> tuple[Mapping[str, Any], tuple[dict[str, object], ...]]:
        counts = dict(rollout_counts or {})
        legacy = [row for row in aggregates if "attempt_id" not in row]
        if legacy:
            if len(legacy) != 1:
                raise ValueError("duplicate legacy aggregate health row for step")
            if len(aggregates) != 1:
                raise ValueError(
                    "cannot select unidentified legacy attempt beside "
                    "identified attempts"
                )
            if attempt_id not in (None, LEGACY_ATTEMPT_ID):
                raise ValueError(f"missing health attempt {attempt_id!r}")
            return self._complete(legacy[0], counts, allow_audit_errors), ()

        discarded: list[dict[str, object]] = []
        selected: Mapping[str, Any] | None = None
        seen: set[str] = set()
        for row in aggregates:
            attempt = str(row.get("attempt_id", ""))
            if not attempt:
                raise ValueError("health aggregate attempt_id must not be empty")
            if attempt in seen:
                raise ValueError(f"duplicate aggregate health attempt: {attempt}")
            seen.add(attempt)
            expected = self._expected_count(row)
            reason = self._incomplete_reason(
                row, require_audit_clean=not counts and not allow_audit_errors
            )
            count = counts.get(attempt, 0)
            if reason is None and counts and expected != count:
                reason = (
                    "missing audit rows: "
                    if expected > count
                    else "duplicate or extra audit rows: "
                ) + f"expected {expected}, found {count}"
            if reason is None and attempt_id is not None and attempt != attempt_id:
                reason = "not the explicitly selected attempt"
            if reason is not None:
                discarded.append(self._discarded(attempt, count, reason))
                continue
            if selected is not None:
                previous = str(selected["attempt_id"])
                discarded.append(
                    self._discarded(
                        previous,
                        counts.get(previous, 0),
                        "superseded by a later complete attempt",
                    )
                )
            selected = row

        present = {
            str(row["attempt_id"]) for row in aggregates if row.get("attempt_id")
        }
        for attempt, count in counts.items():
            if attempt == LEGACY_ATTEMPT_ID:
                if LEGACY_ATTEMPT_ID not in present and len(counts) > 1:
                    if attempt_id is None:
                        raise ValueError(
                            "cannot select unidentified legacy attempt beside "
                            "identified attempts"
                        )
                    discarded.append(
                        self._discarded(
                            attempt,
                            count,
                            "unidentified legacy audit rows cannot join the "
                            "explicit attempt",
                        )
                    )
                continue
            if attempt not in present:
                discarded.append(
                    self._discarded(attempt, count, "no aggregate row; interrupted")
                )

        if attempt_id is not None:
            matching = [
                row for row in aggregates if str(row.get("attempt_id")) == attempt_id
            ]
            if not matching:
                raise ValueError(f"missing health attempt {attempt_id!r}")
            selected = self._complete(
                matching[-1], counts, allow_audit_errors
            )
            if counts and attempt_id not in counts:
                raise ValueError(
                    f"missing health audit attempt {attempt_id!r}; "
                    "aggregate-only history has no per-sample evidence"
                )
        elif selected is None:
            if allow_aggregate_only and not counts:
                return self._complete(
                    aggregates[-1], counts, allow_audit_errors
                ), tuple(discarded)
            reasons = "; ".join(
                f"{item['attempt_id']}: {item['reason']}" for item in discarded
            )
            raise ValueError(
                f"no complete aggregate health attempt: {reasons or 'unknown'}"
            )
        return selected, tuple(discarded)

    def _complete(
        self,
        row: Mapping[str, Any],
        counts: Mapping[str, int],
        allow_audit_errors: bool = False,
    ) -> Mapping[str, Any]:
        reason = self._incomplete_reason(
            row, require_audit_clean=not counts and not allow_audit_errors
        )
        if reason is not None:
            raise ValueError(f"health attempt is incomplete: {reason}")
        expected = self._expected_count(row)
        attempt = str(row.get("attempt_id", LEGACY_ATTEMPT_ID))
        if attempt in counts and counts[attempt] != expected:
            raise ValueError(
                f"health attempt is incomplete: expected {expected} audit rows, "
                f"found {counts[attempt]}"
            )
        return row

    def _incomplete_reason(
        self, row: Mapping[str, Any], require_audit_clean: bool = False
    ) -> str | None:
        data = row.get("data")
        if not isinstance(data, Mapping):
            return "aggregate health row has no data object"
        error = data.get("health/error") or (
            data.get("health/audit_error") if require_audit_clean else None
        )
        if error:
            return str(error)
        self._expected_count(row)
        return None

    def _expected_count(self, row: Mapping[str, Any]) -> int:
        data = row.get("data")
        expected = data.get("health/n") if isinstance(data, Mapping) else None
        if not isinstance(expected, int) or isinstance(expected, bool):
            raise ValueError("aggregate health/n must be an integer")
        return expected

    @staticmethod
    def _discarded(attempt: str, count: int, reason: str) -> dict[str, object]:
        return {"attempt_id": attempt, "record_count": count, "reason": reason}
