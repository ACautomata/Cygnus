"""The scoring-segment batch use case for rubric-rlcr-st.

The batch scores every scoring row through the scoring training gate and
reports per-row verdicts plus per-question scoring-group diagnostics. Invalid
rows are retained in the rows and in the group statistics; they are never
filtered out, re-asked, or imputed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cygnus.reward.reflective import (
    ScoringGateFailure,
    ScoringGateVerdict,
    ScoringTrainingGate,
)


@dataclass(frozen=True)
class ScoringRow:
    """One scoring segment to judge and score."""

    rollout_id: str
    group_id: str
    response_text: str
    outcome: int
    truncated: bool = False


@dataclass(frozen=True)
class ScoredScoringRow:
    """One scoring row with its gate verdict."""

    row: ScoringRow
    verdict: ScoringGateVerdict


@dataclass(frozen=True)
class ScoringGroupDiagnostic:
    """Per-question scoring-group statistics, including invalid rows."""

    group_id: str
    total: int
    accepted: int
    failed: int
    truncated: int
    parse_failures: int
    unique_confidences: int
    failure_reasons: tuple[ScoringGateFailure, ...]


@dataclass(frozen=True)
class ScoringBatchResult:
    """Per-row verdicts and per-group diagnostics for one batch."""

    rows: tuple[ScoredScoringRow, ...]
    groups: tuple[ScoringGroupDiagnostic, ...]


class ScoringTrainingBatch:
    """Score a batch of scoring rows and summarize each scoring group."""

    def __init__(self, gate: ScoringTrainingGate | None = None) -> None:
        self.gate = gate or ScoringTrainingGate()

    def score(self, rows: Sequence[ScoringRow]) -> ScoringBatchResult:
        scored_rows = tuple(
            ScoredScoringRow(
                row=row,
                verdict=self.gate.evaluate(
                    row.response_text,
                    outcome=row.outcome,
                    truncated=row.truncated,
                ),
            )
            for row in rows
        )
        return ScoringBatchResult(
            rows=scored_rows,
            groups=self._group_diagnostics(scored_rows),
        )

    def _group_diagnostics(
        self, scored_rows: tuple[ScoredScoringRow, ...]
    ) -> tuple[ScoringGroupDiagnostic, ...]:
        order: list[str] = []
        grouped: dict[str, list[ScoredScoringRow]] = {}
        for scored in scored_rows:
            group_id = scored.row.group_id
            if group_id not in grouped:
                order.append(group_id)
                grouped[group_id] = []
            grouped[group_id].append(scored)
        return tuple(
            self._diagnostic(group_id, grouped[group_id]) for group_id in order
        )

    def _diagnostic(
        self, group_id: str, scored_rows: list[ScoredScoringRow]
    ) -> ScoringGroupDiagnostic:
        accepted = [scored for scored in scored_rows if scored.verdict.accepted]
        failed = [scored for scored in scored_rows if not scored.verdict.accepted]
        truncated = [scored for scored in scored_rows if scored.row.truncated]
        parse_failures = [
            scored
            for scored in failed
            if scored.verdict.failure_reason is not ScoringGateFailure.TRUNCATED
        ]
        confidences = {scored.verdict.confidence for scored in accepted}
        reasons = tuple(
            dict.fromkeys(
                scored.verdict.failure_reason
                for scored in failed
                if scored.verdict.failure_reason is not None
            )
        )
        return ScoringGroupDiagnostic(
            group_id=group_id,
            total=len(scored_rows),
            accepted=len(accepted),
            failed=len(failed),
            truncated=len(truncated),
            parse_failures=len(parse_failures),
            unique_confidences=len(confidences),
            failure_reasons=reasons,
        )
