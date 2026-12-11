"""Saved-artifact adapter for training/upstream health label comparison.

Business DTOs and rules live in :mod:`cygnus.health.comparison`. This module
only restores persisted records and composes the inner analysis. Its historical
public imports remain available for downstream consumers.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.health.comparison import (
    UPSTREAM_REFERENCE_REVISION,
    AnswerReaskStatus,
    ComparisonSubset,
    HealthCalibrationComparison,
    HealthComparisonReport,
    HealthUpstreamComparisonAnalysis,
    LabelFlipCounts,
    ProtocolMetrics,
    RolloutLabelComparison,
    SavedConfidenceParser,
    SavedConfidenceReadout,
    UpstreamLabeler,
)

__all__ = [
    "UPSTREAM_REFERENCE_REVISION",
    "AnswerReaskStatus",
    "ComparisonSubset",
    "HealthCalibrationComparison",
    "HealthComparisonReport",
    "HealthUpstreamComparison",
    "HealthUpstreamComparisonAnalysis",
    "LabelFlipCounts",
    "ProtocolMetrics",
    "RolloutLabelComparison",
    "SavedConfidenceReader",
    "SavedConfidenceReadout",
    "UpstreamLabeler",
]


class SavedConfidenceReader:
    """Restore confidence text through the adapter, parse through the core."""

    def __init__(self, parser=None) -> None:
        self.parser = SavedConfidenceParser(parser)

    def read(self, audit, reader: HealthAuditReader) -> SavedConfidenceReadout:
        return self.parser.parse(
            audit,
            reader.read_text(audit.scoring_text_ref),
            reader.read_text(audit.reask_text_ref),
        )


class HealthUpstreamComparison:
    """Read one saved checkpoint, then delegate all report business rules."""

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
        self.analysis = HealthUpstreamComparisonAnalysis(self.calibration)

    def compare(
        self,
        audit_path: str | Path,
        step: int,
        train_questions: Iterable[str],
        attempt_id: str | None = None,
    ) -> HealthComparisonReport:
        reader = self.reader or HealthAuditReader(audit_path)
        audits = reader.select_attempt(step, attempt_id)
        if not audits:
            raise ValueError(f"insufficient per-sample evidence for health step {step}")
        pairs = []
        for audit in audits:
            rollout = reader.rollout_record(audit)
            readout = self.confidence_reader.read(audit, reader)
            label = self.labeler.compare(
                audit, rollout.solve_segment, rollout.gold_answer
            )
            pairs.append((readout, label))
        return self.analysis.analyze(pairs, train_questions)
