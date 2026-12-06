"""The reward entry: turn rollout records and a scorer into rewards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .calibration import CalibrationReport, calibrate
from .model import (
    ConfidenceSource,
    Diagnostic,
    ParseStatus,
    RewardConfig,
    RolloutRecord,
)
from .parse import (
    REASK_PROMPT,
    impute_missing,
    parse_confidence,
    parse_reask_confidence,
)
from .rubric import build_scoring_request
from .rules import (
    brier_term,
    compose_reward,
    extract_last_answer,
    format_ok,
    is_correct,
)
from .scorer import ReaskRequest, Scorer


@dataclass(frozen=True)
class RewardEntry:
    reward: float
    diagnostic: Diagnostic


@dataclass(frozen=True)
class BatchResult:
    entries: tuple[RewardEntry, ...]
    calibration: CalibrationReport


def _confidence_from_scoring_segment(
    record: RolloutRecord, scorer: Scorer
) -> tuple[float | None, ParseStatus]:
    request = build_scoring_request(record)
    response = scorer.score(request)
    confidence = parse_confidence(response)
    if confidence is not None:
        return confidence, ParseStatus.SUCCESS

    reask_request = ReaskRequest(
        record=record,
        previous_response=response,
        prompt=REASK_PROMPT,
    )
    reask_response = scorer.reask(reask_request)
    confidence = parse_reask_confidence(reask_response)
    if confidence is not None:
        return confidence, ParseStatus.REASKED_SUCCESS

    return None, ParseStatus.IMPUTED


def _confidence_from_rollout_tag(
    record: RolloutRecord,
) -> tuple[float | None, ParseStatus]:
    confidence = parse_confidence(record.solve_segment)
    if confidence is None:
        return None, ParseStatus.FAILED
    return confidence, ParseStatus.SUCCESS


def _impute_failed_groups(
    records: Sequence[RolloutRecord], confidences: list[float | None]
) -> None:
    groups_with_failures = {
        record.group_id
        for record, confidence in zip(records, confidences)
        if confidence is None
    }
    for group_id in groups_with_failures:
        indices = [
            index
            for index, record in enumerate(records)
            if record.group_id == group_id
        ]
        filled = impute_missing([confidences[index] for index in indices])
        for index, value in zip(indices, filled):
            if confidences[index] is None:
                confidences[index] = value


def score_batch(
    records: Sequence[RolloutRecord],
    scorer: Scorer,
    config: RewardConfig,
) -> BatchResult:
    """Score one batch and aggregate the calibration report.

    The output order matches the input order. Confidence is acquired by the
    configured source. Scoring-segment parse failures are re-asked once, then
    imputed from the mean of valid confidences in the same group (0.5 when the
    group has none).
    """
    records = list(records)
    confidences: list[float | None] = []
    statuses: list[ParseStatus] = []

    for record in records:
        if config.confidence_source is ConfidenceSource.SCORING_SEGMENT:
            confidence, status = _confidence_from_scoring_segment(record, scorer)
        elif config.confidence_source is ConfidenceSource.ROLLOUT_TAG:
            confidence, status = _confidence_from_rollout_tag(record)
        else:
            confidence, status = None, ParseStatus.NOT_APPLICABLE
        confidences.append(confidence)
        statuses.append(status)

    if config.confidence_source is ConfidenceSource.SCORING_SEGMENT:
        _impute_failed_groups(records, confidences)

    entries: list[RewardEntry] = []
    for record, confidence, status in zip(records, confidences, statuses):
        format_valid = format_ok(record.solve_segment, config.format_variant)
        if format_valid:
            answer = extract_last_answer(record.solve_segment)
            outcome = int(
                answer is not None
                and is_correct(record.gold_answer, answer)
            )
            if confidence is not None and config.brier_coefficient > 0.0:
                brier = brier_term(outcome, confidence)
            else:
                brier = 0.0
        else:
            outcome = 0
            brier = 0.0

        reward = compose_reward(
            format_valid,
            outcome,
            brier,
            config.brier_coefficient,
        )
        diagnostic = Diagnostic(
            rollout_id=record.rollout_id,
            format=int(format_valid),
            outcome=outcome,
            confidence=confidence,
            parse_status=status,
            brier_term=brier,
        )
        entries.append(RewardEntry(reward=reward, diagnostic=diagnostic))

    return BatchResult(
        entries=tuple(entries),
        calibration=calibrate(entry.diagnostic for entry in entries),
    )
