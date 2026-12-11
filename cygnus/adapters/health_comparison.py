"""Offline training/upstream label comparison for saved health evidence.

``HealthUpstreamComparison.compare`` is the public report API for #27 and its
#29 consumer. It reads original texts through ``HealthAuditReader``; it never
generates an answer, changes an original health label, or invokes reward code.
The fixed upstream reference is ``be2624b1753d738b9552df4dd6d50ac33b3668ee``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.judge import NormalizedExactMatch
from cygnus.reward.calibration import Calibrator
from cygnus.reward.model import Diagnostic, ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge

UPSTREAM_REFERENCE_REVISION = "be2624b1753d738b9552df4dd6d50ac33b3668ee"


@dataclass(frozen=True)
class RolloutLabelComparison:
    """Independent training, math-only, and fallback-inclusive labels."""

    rollout_id: str
    question_hash: str
    outcome_train: int
    math_verify_outcome: int
    outcome_upstream: int
    exact_match_fallback_accepted: bool

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LabelFlipCounts:
    """Directed flips between the saved training and upstream labels."""

    train_to_upstream: int
    upstream_to_train: int
    total: int
    format_invalid_corrected: int
    exact_match_fallback_accepted: int
    math_verify_only_outcome_changed: int

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AnswerReaskStatus:
    """Whether the original health generation executed answer fallback."""

    executed: bool
    status: str
    applied_to_comparison_labels: bool = False

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ProtocolMetrics:
    """Named supplementary metrics; original ``health/*`` fields are untouched."""

    accuracy: float | None
    auroc: float | None
    brier: float | None
    ece: float | None
    effective_sample_count: int

    def as_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonSubset:
    """One immutable subset of per-rollout labels and their flip counts."""

    record_count: int
    records: tuple[RolloutLabelComparison, ...]
    label_flips: LabelFlipCounts
    excluded_question_count: int
    excluded_questions: tuple[str, ...]
    selection: str
    metrics: dict[str, dict[str, ProtocolMetrics]]
    parse_failure_zero_count: int
    held_out_test_executed: bool = False

    def as_row(self) -> dict[str, object]:
        return {
            "record_count": self.record_count,
            "records": [record.as_row() for record in self.records],
            "label_flips": self.label_flips.as_row(),
            "excluded_question_count": self.excluded_question_count,
            "excluded_questions": list(self.excluded_questions),
            "selection": self.selection,
            "held_out_test_executed": self.held_out_test_executed,
            "metrics": {
                confidence_view: {
                    label_protocol: metrics.as_row()
                    for label_protocol, metrics in labels.items()
                }
                for confidence_view, labels in self.metrics.items()
            },
            "parse_failure_zero_count": self.parse_failure_zero_count,
        }


@dataclass(frozen=True)
class HealthComparisonReport:
    """Side-by-side report; no subset replaces the original full evidence."""

    upstream_reference_revision: str
    full: ComparisonSubset
    answer_reask: AnswerReaskStatus
    deduplicated: ComparisonSubset
    protocol_differences: dict[str, dict[str, object]]
    complete_upstream_protocol_reproduced: bool = False

    def as_row(self) -> dict[str, object]:
        """Return a JSON-compatible report for the downstream composer."""
        return {
            "upstream_reference_revision": self.upstream_reference_revision,
            "full": self.full.as_row(),
            "deduplicated": self.deduplicated.as_row(),
            "answer_reask": self.answer_reask.as_row(),
            "protocol_differences": self.protocol_differences,
            "complete_upstream_protocol_reproduced": (
                self.complete_upstream_protocol_reproduced
            ),
        }


@dataclass(frozen=True)
class SavedConfidenceReadout:
    """The saved final confidence and independently restored pre-imputation value."""

    audit: object
    confidence_scored: float | None


class SavedConfidenceReader:
    """Restore pre-imputation confidence from persisted scoring/reask text."""

    def __init__(self, parser: ConfidenceParser | None = None) -> None:
        self.parser = parser or ConfidenceParser()

    def read(self, audit, reader: HealthAuditReader) -> SavedConfidenceReadout:
        score_text = reader.read_text(audit.scoring_text_ref)
        confidence = self.parser.parse(score_text)
        if confidence is None:
            reask_text = reader.read_text(audit.reask_text_ref)
            confidence = self.parser.parse_reask(reask_text)
        return SavedConfidenceReadout(audit, confidence)


class HealthCalibrationComparison:
    """Reuse the one calibration formula for named confidence protocols."""

    def __init__(self, calibrator: Calibrator | None = None) -> None:
        self.calibrator = calibrator or Calibrator()

    def report(self, pairs) -> dict[str, dict[str, ProtocolMetrics]]:
        pairs = tuple(pairs)
        return {
            "group_imputed": self._labels(pairs, confidence_view="group_imputed"),
            "parse_failure_zero": self._labels(
                pairs, confidence_view="parse_failure_zero"
            ),
        }

    def _labels(self, pairs, confidence_view: str) -> dict[str, ProtocolMetrics]:
        return {
            "train": self._metric(pairs, "outcome_train", confidence_view),
            "upstream": self._metric(pairs, "outcome_upstream", confidence_view),
        }

    def _metric(
        self, pairs, outcome_name: str, confidence_view: str
    ) -> ProtocolMetrics:
        outcomes = [getattr(record, outcome_name) for _, record in pairs]
        confidences = [
            self._confidence(readout, confidence_view) for readout, _ in pairs
        ]
        calibration = self.calibrator.report(
            Diagnostic(
                rollout_id=record.rollout_id,
                format=0,
                outcome=outcome,
                confidence=confidence,
                parse_status=ParseStatus.SUCCESS,
                brier_term=0.0,
            )
            for (_, record), outcome, confidence in zip(pairs, outcomes, confidences)
        )
        return ProtocolMetrics(
            accuracy=sum(outcomes) / len(outcomes) if outcomes else None,
            auroc=calibration.auroc,
            brier=calibration.brier_score,
            ece=calibration.ece,
            effective_sample_count=calibration.n,
        )

    def _confidence(self, readout, confidence_view: str) -> float | None:
        if confidence_view == "group_imputed":
            return readout.audit.confidence_final
        if confidence_view == "parse_failure_zero":
            return (
                readout.confidence_scored
                if readout.confidence_scored is not None
                else 0.0
            )
        raise ValueError(f"unknown confidence protocol: {confidence_view}")


class UpstreamLabeler:
    """Separate math verification from normalized exact-match fallback."""

    def __init__(
        self,
        answer_extractor: AnswerExtractor | None = None,
        outcome_judge: OutcomeJudge | None = None,
        exact_match: NormalizedExactMatch | None = None,
    ) -> None:
        self.answer_extractor = answer_extractor or AnswerExtractor()
        self.outcome_judge = outcome_judge or OutcomeJudge()
        self.exact_match = exact_match or NormalizedExactMatch()

    def compare(self, audit, response: str, gold_answer: str) -> RolloutLabelComparison:
        answer = self.answer_extractor.last_answer(response)
        math_correct = bool(
            answer is not None and self.outcome_judge.is_correct(gold_answer, answer)
        )
        fallback_accepted = bool(
            answer is not None
            and not math_correct
            and self.exact_match.matches(answer, gold_answer)
        )
        return RolloutLabelComparison(
            rollout_id=audit.rollout_id,
            question_hash=audit.question_hash,
            outcome_train=audit.outcome_train,
            math_verify_outcome=int(math_correct),
            outcome_upstream=int(math_correct or fallback_accepted),
            exact_match_fallback_accepted=fallback_accepted,
        )


class HealthUpstreamComparison:
    """Build protocol-comparison evidence from persisted rollouts only."""

    def __init__(
        self,
        reader: HealthAuditReader | None = None,
        labeler: UpstreamLabeler | None = None,
        calibration: HealthCalibrationComparison | None = None,
        confidence_reader: SavedConfidenceReader | None = None,
    ) -> None:
        self.reader = reader
        self.labeler = labeler or UpstreamLabeler()
        self.calibration = calibration or HealthCalibrationComparison()
        self.confidence_reader = confidence_reader or SavedConfidenceReader()

    def compare(
        self,
        audit_path: str | Path,
        step: int,
        train_questions: Iterable[str],
    ) -> HealthComparisonReport:
        """Compare one saved step without generation or reward recomputation.

        ``report.full`` always preserves every saved rollout.
        ``report.deduplicated`` excludes question-content hashes found in
        ``train_questions`` and lists those stable hashes. Each subset has
        ``records``, ``label_flips``, and
        ``metrics[confidence_view][label_protocol]``. Confidence views are
        ``group_imputed`` (saved final confidence) and ``parse_failure_zero``
        (restored scoring/reask confidence, or zero after a failed parse).
        Label protocols are ``train`` and ``upstream``; both provide Accuracy,
        AUROC, Brier, ECE, and effective sample count. ``as_row`` is the JSON-
        compatible API intended for the #29 report composer.
        """
        reader = self.reader or HealthAuditReader(audit_path)
        audits = reader.read(step=step)
        if not audits:
            raise ValueError(f"insufficient per-sample evidence for health step {step}")
        readouts = tuple(self.confidence_reader.read(audit, reader) for audit in audits)
        records = tuple(
            self.labeler.compare(
                audit,
                reader.rollout_record(audit).solve_segment,
                reader.rollout_record(audit).gold_answer,
            )
            for audit in audits
        )
        train_hashes = {
            hashlib.sha256(question.encode("utf-8")).hexdigest()
            for question in train_questions
        }
        excluded = tuple(
            sorted(
                {
                    record.question_hash
                    for record in records
                    if record.question_hash in train_hashes
                }
            )
        )
        kept = tuple(
            (readout, record)
            for readout, record in zip(readouts, records)
            if record.question_hash not in train_hashes
        )
        answer_reask_used = any(audit.answer_reask_used for audit in audits)
        return HealthComparisonReport(
            upstream_reference_revision=UPSTREAM_REFERENCE_REVISION,
            full=self._subset(zip(readouts, records)),
            deduplicated=self._subset(
                kept,
                excluded_question_count=len(excluded),
                excluded_questions=excluded,
                selection="excludes_health_train_question_overlap",
            ),
            answer_reask=AnswerReaskStatus(
                executed=answer_reask_used,
                status=(
                    "recorded_in_health"
                    if answer_reask_used
                    else "not_executed_in_health"
                ),
            ),
            protocol_differences=self._protocol_differences(),
        )

    def _protocol_differences(self) -> dict[str, dict[str, object]]:
        return {
            "dataset": {
                "aligned": False,
                "upstream": "Big-Math-Digits test without a 500-item prefix limit",
                "health": "fixed health slice, potentially overlapping train questions",
            },
            "decoding": {
                "aligned": False,
                "upstream": "temperature=0, seed=42",
                "health": "saved health decoding configuration (T10: temperature=0.7, seed=43)",
            },
            "rollouts": {
                "aligned": False,
                "upstream": "n=1 by default",
                "health": "saved rollouts per question (T10: n=4)",
            },
            "confidence_source": {
                "aligned": False,
                "upstream": "confidence tag in solve response or confidence reask",
                "health": "rubric scoring segment plus confidence reask and group imputation",
            },
            "answer_reask": {
                "aligned": False,
                "upstream": "ans_at_end answer fallback may be executed",
                "health": "not_executed",
                "offline_fallback_fabricated": False,
            },
        }

    def _subset(
        self,
        pairs,
        excluded_question_count: int = 0,
        excluded_questions: tuple[str, ...] = (),
        selection: str = "all_saved_rollouts",
    ) -> ComparisonSubset:
        pairs = tuple(pairs)
        records = tuple(record for _, record in pairs)
        flips = LabelFlipCounts(
            train_to_upstream=sum(
                record.outcome_train == 0 and record.outcome_upstream == 1
                for record in records
            ),
            upstream_to_train=sum(
                record.outcome_train == 1 and record.outcome_upstream == 0
                for record in records
            ),
            total=sum(
                record.outcome_train != record.outcome_upstream for record in records
            ),
            format_invalid_corrected=sum(
                not readout.audit.format_valid and record.outcome_upstream == 1
                for readout, record in pairs
            ),
            exact_match_fallback_accepted=sum(
                record.exact_match_fallback_accepted for record in records
            ),
            math_verify_only_outcome_changed=sum(
                readout.audit.outcome_train != record.math_verify_outcome
                for readout, record in pairs
            ),
        )
        return ComparisonSubset(
            record_count=len(records),
            records=records,
            label_flips=flips,
            excluded_question_count=excluded_question_count,
            excluded_questions=excluded_questions,
            selection=selection,
            metrics=self.calibration.report(pairs),
            parse_failure_zero_count=sum(
                readout.confidence_scored is None for readout, _ in pairs
            ),
        )
