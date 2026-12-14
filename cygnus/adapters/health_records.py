"""Persisted health audit records and JSONL snapshot helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, ClassVar

from cygnus.health.attempts import LEGACY_ATTEMPT_ID

HEALTH_AUDIT_SCHEMA_VERSION = 2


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
                    yield line_number, TornJsonlLine("truncated UTF-8")
                    continue
                try:
                    row = json.loads(text)
                except json.JSONDecodeError as error:
                    if not complete and handle.tell() > last_offset:
                        yield line_number, TornJsonlLine(error.msg)
                        continue
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                if mark_unterminated and not complete and handle.tell() > last_offset:
                    yield line_number, TornJsonlLine("complete JSON without final newline")
                    continue
                yield line_number, row

    def read(self, path: Path) -> tuple[list[tuple[int, object]], list[str]]:
        rows = []
        torn = []
        for line_number, row in self.iter_rows(path):
            if isinstance(row, TornJsonlLine):
                torn.append(f"{path}:{line_number}: {row}")
            else:
                rows.append((line_number, row))
        return rows, torn

    def repair_for_append(self, path: Path) -> list[str]:
        """Remove an incomplete tail, or add its missing record boundary."""
        damaged = []
        for line_number, row in self.iter_rows(path, mark_unterminated=True):
            if isinstance(row, TornJsonlLine):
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
class TornJsonlLine:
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
    # The gate width the reward used, taken from the kernel diagnostic that
    # produced the reward. It is meaningful only for the bimodal shape, so
    # paper runs record ``None``; a bimodal run records the tau its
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

