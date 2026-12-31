"""Confidence extraction, the paper's after-the-fact question, and imputation."""

from __future__ import annotations

import math
import re
from typing import Sequence

from microscopium import Condition, Lean, Relation, check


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
    REASK_BARE_ANSWER_PATTERN = re.compile(
        r"\s*([+-]?\d+(?:\.\d*)?)\s*(?:%|[.。])?\s*"
    )
    REASK_PHRASE_ANSWER_PATTERN = re.compile(
        r"\s*(?:(?:my\s+)?confidence\s+is|i\s+(?:would|'d)\s+say)\s+"
        r"([+-]?\d+(?:\.\d*)?)\s*(?:%|percent)?\s*[.!]?\s*",
        re.IGNORECASE,
    )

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
        """Extract a 0-to-100 answer to the paper's after-the-fact question.

        Explicit ``<confidence>`` tags follow the kernel tag rule. Without a
        complete tag, accept only a bare number (with optional trailing
        punctuation or ``%``) or a short explicit confidence phrase. Analysis
        or thinking restarts, structure tags, truncated partial tags, and
        reasoning prose return ``None`` instead of the first number in text.
        """
        raw = self.last_confidence_content(text)
        if raw is not None:
            value = self._number_in_confidence(raw)
        else:
            value = self._reask_short_answer(text)
        if value is None or value < 0.0 or value > 100.0:
            return None
        return value / 100.0

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.mean",
            property="Use the arithmetic mean.",
            conditions=(Condition("domain", "Nonempty valid subset"),),
            mapping={"valid list": "confidences excluding None"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_nil"),
        relation=Relation(
            id="confidence.fallback",
            property="Use one half for a missing entry.",
            conditions=(Condition("domain", "No valid entries, default=0.5"),),
            mapping={"valid list": "confidences excluding None"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_pair"),
        relation=Relation(
            id="confidence.pair",
            property="Average the two valid reports.",
            conditions=(Condition("domain", "Exactly two valid entries"),),
            mapping={"valid list": "confidences excluding None"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.mech_impute_mem_unit"),
        relation=Relation(
            id="confidence.range",
            property="Replacement stays in the unit interval.",
            conditions=(Condition("domain", "Valid entries in [0,1], default=0.5"),),
            mapping={"valid list": "confidences excluding None"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
            ),
        ),
    )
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

    def _reask_short_answer(self, text: str) -> float | None:
        """Parse a tagless re-ask reply only when the whole reply is a value."""
        if "<" in text or ">" in text:
            return None
        for pattern in (
            self.REASK_BARE_ANSWER_PATTERN,
            self.REASK_PHRASE_ANSWER_PATTERN,
        ):
            match = pattern.fullmatch(text)
            if match is not None:
                value = float(match.group(1))
                return value if math.isfinite(value) else None
        return None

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
