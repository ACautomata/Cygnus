"""Deterministic metric formatting shared by comparison and run reports."""

from __future__ import annotations


class MetricFormat:
    """Formats measured and reference metrics for Markdown reports."""

    @staticmethod
    def percent(value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.2f}"

    @staticmethod
    def metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    @staticmethod
    def precise_metric(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    @staticmethod
    def signed_percentage_points(
        actual: float | None, expected: float | None
    ) -> str:
        if actual is None or expected is None:
            return "n/a"
        return f"{100 * (actual - expected):+.2f}"

    @staticmethod
    def signed_metric(
        actual: float | None, expected: float | None
    ) -> str:
        if actual is None or expected is None:
            return "n/a"
        return f"{actual - expected:+.4f}"
