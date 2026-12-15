"""Exhaustive verification of the calibration metric contract.

Scope: every multiset of (confidence, outcome) pairs of size 0..N drawn from
a fixed confidence lattice. For each case, the real ``Calibrator`` must agree
with independently coded reference definitions of AUROC, Brier score, and ECE
(equal-width bins with infinite outer edges, ties counted as half pairs), must
keep its values inside [0, 1], and must not depend on input order.

Run:  uv run python .claude/skills/verify-calibration-metrics/check_calibration.py
Exit: 0 when every case agrees, 1 when any case disagrees.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

SOURCE_ROOT = Path(__file__).resolve().parents[3]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.reward.calibration import Calibrator

Pair = tuple[float, int]


@dataclass(frozen=True)
class Failure:
    """One case where the real code and the reference disagree."""

    check: str
    detail: str
    pairs: tuple[Pair, ...]

    def as_row(self) -> dict[str, object]:
        return {"check": self.check, "detail": self.detail, "pairs": list(self.pairs)}


class ReferenceMetrics:
    """Independent definitions of the three metrics (O(n^2), no shared code)."""

    def auroc(self, pairs: Sequence[Pair]) -> float | None:
        positives = sum(outcome for _, outcome in pairs)
        negatives = len(pairs) - positives
        if positives == 0 or negatives == 0:
            return None
        credit = 0.0
        for confidence_pos, outcome_pos in pairs:
            for confidence_neg, outcome_neg in pairs:
                if outcome_pos != 1 or outcome_neg != 0:
                    continue
                if confidence_pos > confidence_neg:
                    credit += 1.0
                elif confidence_pos == confidence_neg:
                    credit += 0.5
        return credit / (positives * negatives)

    def brier(self, pairs: Sequence[Pair]) -> float | None:
        if not pairs:
            return None
        return sum(
            (confidence - outcome) * (confidence - outcome)
            for confidence, outcome in pairs
        ) / len(pairs)

    def ece(self, pairs: Sequence[Pair], n_bins: int) -> float | None:
        if not pairs:
            return None
        totals = [0] * n_bins
        confidence_sums = [0.0] * n_bins
        outcome_sums = [0] * n_bins
        for confidence, outcome in pairs:
            bin_index = self._bin(confidence, n_bins)
            totals[bin_index] += 1
            confidence_sums[bin_index] += confidence
            outcome_sums[bin_index] += outcome
        error = 0.0
        for total, confidence_sum, outcome_sum in zip(
            totals, confidence_sums, outcome_sums
        ):
            if total == 0:
                continue
            error += (total / len(pairs)) * abs(
                confidence_sum / total - outcome_sum / total
            )
        return error

    def _bin(self, confidence: float, n_bins: int) -> int:
        """Locate ``confidence`` in half-open [lower, upper) equal-width bins."""
        for index in range(n_bins):
            lower = -math.inf if index == 0 else index / n_bins
            upper = math.inf if index == n_bins - 1 else (index + 1) / n_bins
            if lower <= confidence < upper:
                return index
        raise AssertionError(f"confidence {confidence} matched no bin")


class ExhaustiveCases:
    """Every multiset of (confidence, outcome) pairs up to ``max_size``."""

    LATTICE = tuple(index / 10 for index in range(11))

    def cases(self, max_size: int) -> Iterator[tuple[Pair, ...]]:
        types = tuple(
            (confidence, outcome)
            for confidence in self.LATTICE
            for outcome in (0, 1)
        )
        for size in range(max_size + 1):
            yield from itertools.combinations_with_replacement(types, size)


class CalibrationContractVerifier:
    """Compare the real Calibrator with the references over every case."""

    def __init__(
        self,
        calibrator: Calibrator | None = None,
        reference: ReferenceMetrics | None = None,
        tolerance: float = 1e-12,
    ) -> None:
        self.calibrator = calibrator or Calibrator()
        self.reference = reference or ReferenceMetrics()
        self.tolerance = tolerance
        self.checked = 0
        self.failures: list[Failure] = []

    def run(self, max_size: int, n_bins_values: Sequence[int]) -> int:
        rng = random.Random(20261213)
        for pairs in ExhaustiveCases().cases(max_size):
            confidences = [confidence for confidence, _ in pairs]
            outcomes = [outcome for _, outcome in pairs]
            self.checked += 1
            self._check_auroc(pairs, confidences, outcomes)
            self._check_brier(pairs, confidences, outcomes)
            for n_bins in n_bins_values:
                self._check_ece(pairs, confidences, outcomes, n_bins)
            self._check_order(pairs, confidences, outcomes, n_bins_values, rng)
        return 0 if not self.failures else 1

    def report(self) -> dict[str, object]:
        return {
            "checked_cases": self.checked,
            "failure_count": len(self.failures),
            "failures": [failure.as_row() for failure in self.failures[:20]],
            "lattice": list(ExhaustiveCases.LATTICE),
            "tolerance": self.tolerance,
        }

    def _check_auroc(
        self, pairs: tuple[Pair, ...], confidences: list[float], outcomes: list[int]
    ) -> None:
        actual = self.calibrator.auroc(confidences, outcomes)
        expected = self.reference.auroc(pairs)
        self._compare("auroc", actual, expected, pairs)
        if actual is not None and not 0.0 <= actual <= 1.0:
            self.failures.append(Failure("auroc_range", f"auroc={actual}", pairs))

    def _check_brier(
        self, pairs: tuple[Pair, ...], confidences: list[float], outcomes: list[int]
    ) -> None:
        actual = self.calibrator.brier_score(confidences, outcomes)
        expected = self.reference.brier(pairs)
        self._compare("brier", actual, expected, pairs)
        if actual is not None and not 0.0 <= actual <= 1.0:
            self.failures.append(Failure("brier_range", f"brier={actual}", pairs))

    def _check_ece(
        self,
        pairs: tuple[Pair, ...],
        confidences: list[float],
        outcomes: list[int],
        n_bins: int,
    ) -> None:
        actual = self.calibrator.expected_calibration_error(
            confidences, outcomes, n_bins
        )
        expected = self.reference.ece(pairs, n_bins)
        self._compare(f"ece_bins={n_bins}", actual, expected, pairs)
        if actual is not None and not 0.0 <= actual <= 1.0:
            self.failures.append(
                Failure(f"ece_range_bins={n_bins}", f"ece={actual}", pairs)
            )

    def _check_order(
        self,
        pairs: tuple[Pair, ...],
        confidences: list[float],
        outcomes: list[int],
        n_bins_values: Sequence[int],
        rng: random.Random,
    ) -> None:
        if len(pairs) < 2:
            return
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        shuffled_confidences = [confidence for confidence, _ in shuffled]
        shuffled_outcomes = [outcome for _, outcome in shuffled]
        self._compare(
            "auroc_order",
            self.calibrator.auroc(shuffled_confidences, shuffled_outcomes),
            self.calibrator.auroc(confidences, outcomes),
            pairs,
        )
        self._compare(
            "brier_order",
            self.calibrator.brier_score(shuffled_confidences, shuffled_outcomes),
            self.calibrator.brier_score(confidences, outcomes),
            pairs,
        )
        for n_bins in n_bins_values:
            self._compare(
                f"ece_order_bins={n_bins}",
                self.calibrator.expected_calibration_error(
                    shuffled_confidences, shuffled_outcomes, n_bins
                ),
                self.calibrator.expected_calibration_error(
                    confidences, outcomes, n_bins
                ),
                pairs,
            )

    def _compare(
        self,
        check: str,
        actual: float | None,
        expected: float | None,
        pairs: tuple[Pair, ...],
    ) -> None:
        if actual is None or expected is None:
            if actual != expected:
                self.failures.append(
                    Failure(check, f"actual={actual} expected={expected}", pairs)
                )
            return
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=self.tolerance):
            self.failures.append(
                Failure(check, f"actual={actual!r} expected={expected!r}", pairs)
            )


class CalibrationCheckCommand:
    """Command-line entry that prints one JSON summary."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        verifier = CalibrationContractVerifier()
        exit_code = verifier.run(
            max_size=args.max_size,
            n_bins_values=tuple(args.bins),
        )
        print(json.dumps(verifier.report(), ensure_ascii=False, sort_keys=True))
        return exit_code

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Exhaustively check the calibration metric contract."
        )
        parser.add_argument("--max-size", type=int, default=5)
        parser.add_argument("--bins", type=int, nargs="+", default=[1, 2, 3, 10])
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return CalibrationCheckCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
