"""Calibration metrics, matching the paper's evaluation code."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from cygnus.reward.model import Diagnostic


@dataclass(frozen=True)
class CalibrationReport:
    """Aggregate metrics over the diagnostics of one batch."""

    n: int
    auroc: float | None
    brier_score: float | None
    ece: float | None


class Calibrator:
    """Computes the paper's calibration metrics over diagnostics."""

    def auroc(
        self, confidences: Sequence[float], outcomes: Sequence[int]
    ) -> float | None:
        """Area under the ROC curve, with tied scores counted as half pairs."""
        pairs = self._pairs(confidences, outcomes)
        positives = sum(outcome for _, outcome in pairs)
        negatives = len(pairs) - positives
        if positives == 0 or negatives == 0:
            return None

        ordered = sorted(pairs, key=lambda pair: pair[0])
        rank_sum_positives = 0.0
        index = 0
        while index < len(ordered):
            next_index = index + 1
            while (
                next_index < len(ordered)
                and ordered[next_index][0] == ordered[index][0]
            ):
                next_index += 1
            average_rank = ((index + 1) + next_index) / 2.0
            for position in range(index, next_index):
                if ordered[position][1]:
                    rank_sum_positives += average_rank
            index = next_index

        return (
            rank_sum_positives - positives * (positives + 1) / 2.0
        ) / (positives * negatives)

    def brier_score(
        self, confidences: Sequence[float], outcomes: Sequence[int]
    ) -> float | None:
        """Mean squared difference between confidence and outcome."""
        pairs = self._pairs(confidences, outcomes)
        if not pairs:
            return None
        return sum(
            (confidence - outcome) ** 2 for confidence, outcome in pairs
        ) / len(pairs)

    def expected_calibration_error(
        self,
        confidences: Sequence[float],
        outcomes: Sequence[int],
        n_bins: int = 10,
    ) -> float | None:
        """ECE with ``n_bins`` equal-width bins and infinite outer edges."""
        pairs = self._pairs(confidences, outcomes)
        if not pairs:
            return None

        edges = [-math.inf]
        edges.extend(index / n_bins for index in range(1, n_bins))
        edges.append(math.inf)

        counts = [0] * n_bins
        confidence_sums = [0.0] * n_bins
        outcome_sums = [0] * n_bins
        for confidence, outcome in pairs:
            bin_index = bisect.bisect_right(edges, confidence) - 1
            bin_index = min(max(bin_index, 0), n_bins - 1)
            counts[bin_index] += 1
            confidence_sums[bin_index] += confidence
            outcome_sums[bin_index] += outcome

        total = len(pairs)
        error = 0.0
        for count, confidence_sum, outcome_sum in zip(
            counts, confidence_sums, outcome_sums
        ):
            if count == 0:
                continue
            mean_confidence = confidence_sum / count
            mean_outcome = outcome_sum / count
            error += (count / total) * abs(mean_confidence - mean_outcome)
        return error

    def report(self, diagnostics: Iterable[Diagnostic]) -> CalibrationReport:
        """Aggregate diagnostics that carry a confidence value."""
        confidences: list[float] = []
        outcomes: list[int] = []
        for diagnostic in diagnostics:
            if diagnostic.confidence is None:
                continue
            confidences.append(diagnostic.confidence)
            outcomes.append(diagnostic.outcome)

        return CalibrationReport(
            n=len(confidences),
            auroc=self.auroc(confidences, outcomes),
            brier_score=self.brier_score(confidences, outcomes),
            ece=self.expected_calibration_error(confidences, outcomes),
        )

    def _pairs(
        self, confidences: Sequence[float], outcomes: Sequence[int]
    ) -> list[tuple[float, int]]:
        if len(confidences) != len(outcomes):
            raise ValueError("confidences and outcomes must have equal length")
        return [
            (float(confidence), int(outcome))
            for confidence, outcome in zip(confidences, outcomes)
        ]
