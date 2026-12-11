"""Identity-safe checkpoint views shared by paired and bootstrap analyses."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, TypeVar

Record = TypeVar("Record")


@dataclass(frozen=True)
class CheckpointEvidenceView:
    """Align saved audits and labels by stable rollout/question identity."""

    records: tuple[Record, ...]
    comparison: object
    deduplicated: object

    @classmethod
    def create(
        cls,
        records: Iterable[Record],
        comparison: Any,
    ) -> CheckpointEvidenceView:
        records = tuple(records)
        labels = cls._label_index(comparison.full.records)
        identities = {cls._identity(record) for record in records}
        if len(identities) != len(records):
            raise ValueError(
                "duplicate checkpoint rollout identity on "
                "(question_hash, rollout_id); identical question text in two "
                "slices must use distinct slice/rollout identities before "
                "question-level pairing"
            )
        extra = labels.keys() - identities
        if extra:
            raise ValueError(f"comparison labels without saved audits: {sorted(extra)}")
        missing = identities - labels.keys()
        if missing:
            raise ValueError(
                f"missing comparison labels for rollouts: {sorted(missing)}"
            )
        return cls(records, comparison.full, comparison.deduplicated)

    def labeled(self, *, deduplicated: bool = False) -> tuple[tuple[Record, Any], ...]:
        subset = self.deduplicated if deduplicated else self.comparison
        labels = self._label_index(subset.records)
        return tuple(
            (record, labels[identity])
            for record in self.records
            if (identity := self._identity(record)) in labels
        )

    @staticmethod
    def _identity(record) -> tuple[str, str]:
        return record.question_hash, record.rollout_id

    @staticmethod
    def _label_index(
        records: Iterable[Any],
    ) -> dict[tuple[str, str], Any]:
        labels = {}
        for record in records:
            identity = record.question_hash, record.rollout_id
            if identity in labels:
                raise ValueError(f"duplicate comparison rollout identity: {identity}")
            labels[identity] = record
        return labels
