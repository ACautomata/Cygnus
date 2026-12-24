"""Shared acceptance criterion model and overall-status precedence rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class CriterionStatus(str, Enum):
    """The only statuses an acceptance criterion or report can carry."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"
    REPORT = "REPORT"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class CriterionResult:
    """One acceptance criterion and the evidence available for its verdict."""

    criterion_id: str
    title: str
    status: CriterionStatus
    evidence: str

    def __post_init__(self) -> None:
        if not isinstance(self.criterion_id, str) or not self.criterion_id.strip():
            raise ValueError("criterion_id must be a non-empty string")
        if not isinstance(self.status, CriterionStatus):
            object.__setattr__(self, "status", CriterionStatus(self.status))
        if not isinstance(self.title, str) or not self.title:
            raise ValueError(f"{self.criterion_id}: criterion title is missing")
        if not isinstance(self.evidence, str):
            raise ValueError(
                f"{self.criterion_id}: criterion evidence must be a string"
            )

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, object], context: str
    ) -> CriterionResult:
        criterion_id = payload.get("criterion_id")
        status = payload.get("status")
        if not isinstance(criterion_id, str) or not criterion_id:
            raise ValueError(f"{context}: criterion_id must be a non-empty string")
        try:
            parsed = CriterionStatus(status)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: criterion {criterion_id} has invalid status {status!r}"
            ) from error
        return cls(
            criterion_id=criterion_id,
            title=str(payload.get("title") or criterion_id),
            status=parsed,
            evidence=str(payload.get("evidence") or ""),
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "criterion_id": self.criterion_id,
            "title": self.title,
            "status": self.status.value,
            "evidence": self.evidence,
        }


class CriterionStatusPolicy:
    """Aggregates criterion outcomes into one overall report status."""

    def overall_status(
        self,
        statuses: Sequence[CriterionStatus | str],
        evaluation_complete: bool,
    ) -> CriterionStatus:
        parsed = {
            CriterionStatus(status)
            for status in statuses
            if CriterionStatus(status) != CriterionStatus.REPORT
        }
        if CriterionStatus.FAIL in parsed:
            return CriterionStatus.FAIL
        if parsed == {CriterionStatus.PASS} and evaluation_complete:
            return CriterionStatus.PASS
        return CriterionStatus.INCOMPLETE
