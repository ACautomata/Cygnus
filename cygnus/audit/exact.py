"""Exact rational input parsing and display without any Python float path."""

from __future__ import annotations

from fractions import Fraction

from cygnus.audit.model import AuditDeclarationError


class ExactRational:
    """Single exact-rational parser shared by every research audit adapter."""

    def parse(self, value: object, field: str = "value") -> Fraction:
        if isinstance(value, bool) or isinstance(value, float):
            raise AuditDeclarationError(
                f"{field} must be an exact rational string or integer; Python float is forbidden"
            )
        if isinstance(value, Fraction):
            return value
        if isinstance(value, int):
            return Fraction(value)
        if isinstance(value, str):
            try:
                return Fraction(value)
            except (ValueError, ZeroDivisionError) as exc:
                raise AuditDeclarationError(
                    f"invalid exact rational for {field}: {value!r}"
                ) from exc
        raise AuditDeclarationError(
            f"{field} must be an exact rational string or integer"
        )

    def display(self, value: str | None, limit: int = 24, digits: int = 6) -> str:
        """Human-readable exact text, truncating long fractions as a decimal string."""
        if value is None:
            return "无"
        if len(value) <= limit:
            return value
        try:
            fraction = Fraction(value)
        except (ValueError, ZeroDivisionError):
            return value
        sign = "-" if fraction < 0 else ""
        scaled = (abs(fraction.numerator) * (10 ** digits)) // fraction.denominator
        whole, remainder = divmod(scaled, 10 ** digits)
        return f"{sign}{whole}.{remainder:0{digits}d} (truncated)"


exact_rational = ExactRational()
