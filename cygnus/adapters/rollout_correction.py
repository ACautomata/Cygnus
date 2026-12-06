"""Distribution diagnostics for token-level truncated importance weights.

verl's rollout-correction helper computes the applied IS weights while it
builds the policy loss. This module turns the masked weights into quantiles
and a fixed histogram. It is pure Python so it can be tested without torch and
called from the auditable verl patch with ``tensor.tolist()``.

The returned keys have no prefix; verl adds ``rollout_corr/`` to every metric
of the rollout-correction helper.
"""

from __future__ import annotations

from typing import Sequence


class ImportanceWeightDistribution:
    """Summarises applied IS weights as quantiles and a fixed histogram."""

    QUANTILES = (
        (0.01, "p01"),
        (0.10, "p10"),
        (0.25, "p25"),
        (0.50, "p50"),
        (0.75, "p75"),
        (0.90, "p90"),
        (0.99, "p99"),
    )
    BIN_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)

    def summarize(self, values: Sequence[float]) -> dict[str, float]:
        """Return quantile and histogram fractions of the given weights."""
        ordered = sorted(float(value) for value in values)
        if not ordered:
            return {}
        summary = self._quantiles(ordered)
        summary.update(self._histogram(ordered))
        return summary

    def _quantiles(self, ordered: Sequence[float]) -> dict[str, float]:
        summary: dict[str, float] = {}
        for level, name in self.QUANTILES:
            summary[f"rollout_is_quantile_{name}"] = self._quantile(
                ordered, level
            )
        return summary

    def _quantile(self, ordered: Sequence[float], level: float) -> float:
        position = (len(ordered) - 1) * level
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

    def _histogram(self, ordered: Sequence[float]) -> dict[str, float]:
        total = len(ordered)
        summary: dict[str, float] = {}
        last = len(self.BIN_EDGES) - 2
        for index in range(len(self.BIN_EDGES) - 1):
            lower = self.BIN_EDGES[index]
            upper = self.BIN_EDGES[index + 1]
            count = sum(
                lower <= value < upper
                if index != last
                else lower <= value <= upper
                for value in ordered
            )
            summary[
                f"rollout_is_histogram_{lower:.2f}_{upper:.2f}"
            ] = count / total
        return summary
