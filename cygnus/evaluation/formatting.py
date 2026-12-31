"""Deterministic metric formatting shared by comparison and run reports."""

from __future__ import annotations


class MetricFormat:
    """Formats measured and reference metrics for Markdown reports."""

    def percent(self, value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.2f}"

    def metric(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    def precise_metric(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    def signed_percentage_points(
        self,
        actual: float | None, expected: float | None
    ) -> str:
        if actual is None or expected is None:
            return "n/a"
        return f"{100 * (actual - expected):+.2f}"

    def signed_metric(
        self,
        actual: float | None, expected: float | None
    ) -> str:
        if actual is None or expected is None:
            return "n/a"
        return f"{actual - expected:+.4f}"


metric_format = MetricFormat()
