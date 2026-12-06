"""Reward rules copied from the RLCR paper code (``reward_fns.py``)."""

from __future__ import annotations

import re

from math_verify import parse, verify

from .parse import last_confidence_content

_FORMAT_PATTERNS = {
    "ta": r".*?</think>\s*<answer>.*?</answer>\s*\Z",
    "tabc": (
        r".*?</think>\s*<answer>.*?</answer>\s*"
        r"<analysis>.*?</analysis>\s*"
        r"<confidence>.*?</confidence>\s*\Z"
    ),
}


def format_ok(content: str, variant: str) -> bool:
    """Return whether ``content`` follows the paper's format pattern.

    ``variant`` is ``"ta"`` or ``"tabc"``. For a variant with a confidence
    tag, the paper also requires the last tag to hold a float in [0, 1].
    """
    try:
        pattern = _FORMAT_PATTERNS[variant]
    except KeyError as exc:
        raise ValueError(f"unknown format variant: {variant!r}") from exc

    if re.match(pattern, content, re.DOTALL | re.MULTILINE) is None:
        return False

    if "c" in variant:
        raw = last_confidence_content(content)
        if raw is None:
            return False
        try:
            confidence = float(raw)
        except ValueError:
            return False
        return 0.0 <= confidence <= 1.0

    return True


_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.MULTILINE)


def extract_last_answer(content: str) -> str | None:
    """Return the content of the last <answer> tag, as the paper code does."""
    matches = _ANSWER_RE.findall(content)
    return matches[-1] if matches else None


def is_correct(gold_answer: str, answer: str) -> bool:
    """Grade ``answer`` with math-verify, in the paper's argument order."""
    try:
        return bool(verify(gold_answer, parse(answer)))
    except Exception:
        return False


def brier_term(outcome: int, confidence: float) -> float:
    """Return ``1 - (outcome - confidence) ** 2``."""
    return 1.0 - (float(outcome) - float(confidence)) ** 2


def compose_reward(
    format_valid: bool,
    outcome: int,
    brier: float,
    brier_coefficient: float,
) -> float:
    """Compose the paper-code reward.

    Format failure zeroes all three terms. The outcome term and the Brier
    term are already zero in that case, so the reward is zero.
    """
    if not format_valid:
        return 0.0
    return 0.5 + 0.5 * float(outcome) + brier_coefficient * brier
