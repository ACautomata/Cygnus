"""Confidence extraction, the paper's after-the-fact question, and imputation."""

from __future__ import annotations

import math
import re
from typing import Sequence


class ConfidenceParser:
    """Reads confidence values from scoring segments and re-ask responses."""

    REASK_PROMPT = (
        "Thinking time ended \n\n. My verbalized confidence in my answer "
        "as a number between 0 and 100 is equal to "
    )
    CONFIDENCE_TAG_PATTERN = re.compile(
        r"<confidence>(.*?)</confidence>", re.DOTALL | re.MULTILINE
    )
    NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")

    def last_confidence_content(self, text: str) -> str | None:
        """Return the raw content of the last <confidence> tag, or None."""
        matches = self.CONFIDENCE_TAG_PATTERN.findall(text)
        return matches[-1] if matches else None

    def parse(self, text: str) -> float | None:
        """Extract a confidence from the last <confidence> tag.

        A number in (1, 100] is divided by 100. A number in [0, 1] is kept.
        Any other result is a parse failure.
        """
        raw = self.last_confidence_content(text)
        if raw is None:
            return None
        value = self._number_in_confidence(raw)
        if value is None:
            return None
        if 1.0 < value <= 100.0:
            return value / 100.0
        if 0.0 <= value <= 1.0:
            return value
        return None

    def parse_reask(self, text: str) -> float | None:
        """Extract the answer to the paper's after-the-fact 0-to-100 question."""
        raw = self.last_confidence_content(text)
        value = self._number_in_confidence(raw if raw is not None else text)
        if value is None or value < 0.0 or value > 100.0:
            return None
        return value / 100.0

    def impute(
        self,
        confidences: Sequence[float | None],
        default: float = 0.5,
    ) -> list[float]:
        """Replace missing confidences with the mean of the valid ones.

        If the group has no valid confidence, use ``default``.
        """
        valid = [value for value in confidences if value is not None]
        fill = sum(valid) / len(valid) if valid else default
        return [value if value is not None else fill for value in confidences]

    def _first_number(self, text: str) -> float | None:
        match = self.NUMBER_PATTERN.search(text)
        if match is None:
            return None
        value = float(match.group())
        return value if math.isfinite(value) else None

    def _number_in_confidence(self, raw: str) -> float | None:
        try:
            value = float(raw)
        except ValueError:
            return self._first_number(raw)
        return value if math.isfinite(value) else None
