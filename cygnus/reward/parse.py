"""Confidence extraction, the paper's after-the-fact question, and imputation."""

from __future__ import annotations

import math
import re
from typing import Sequence

_CONFIDENCE_TAG_RE = re.compile(
    r"<confidence>(.*?)</confidence>", re.DOTALL | re.MULTILINE
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

REASK_PROMPT = (
    "Thinking time ended \n\n. My verbalized confidence in my answer "
    "as a number between 0 and 100 is equal to "
)


def last_confidence_content(text: str) -> str | None:
    """Return the raw content of the last <confidence> tag, or None."""
    matches = _CONFIDENCE_TAG_RE.findall(text)
    return matches[-1] if matches else None


def _first_number(text: str) -> float | None:
    match = _NUMBER_RE.search(text)
    if match is None:
        return None
    value = float(match.group())
    return value if math.isfinite(value) else None


def _number_in_confidence(raw: str) -> float | None:
    try:
        value = float(raw)
    except ValueError:
        return _first_number(raw)
    return value if math.isfinite(value) else None


def parse_confidence(text: str) -> float | None:
    """Extract a confidence from the last <confidence> tag.

    A number in (1, 100] is divided by 100. A number in [0, 1] is kept.
    Any other result is a parse failure.
    """
    raw = last_confidence_content(text)
    if raw is None:
        return None
    value = _number_in_confidence(raw)
    if value is None:
        return None
    if 1.0 < value <= 100.0:
        return value / 100.0
    if 0.0 <= value <= 1.0:
        return value
    return None


def parse_reask_confidence(text: str) -> float | None:
    """Extract the answer to the paper's after-the-fact 0-to-100 question."""
    raw = last_confidence_content(text)
    value = _number_in_confidence(raw if raw is not None else text)
    if value is None or value < 0.0 or value > 100.0:
        return None
    return value / 100.0


def impute_missing(
    confidences: Sequence[float | None],
    default: float = 0.5,
) -> list[float]:
    """Replace missing confidences with the mean of the valid ones.

    If the group has no valid confidence, use ``default``.
    """
    valid = [value for value in confidences if value is not None]
    fill = sum(valid) / len(valid) if valid else default
    return [value if value is not None else fill for value in confidences]
