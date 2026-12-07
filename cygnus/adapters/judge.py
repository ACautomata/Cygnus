"""Correctness judgement at the evaluation seam.

Math correctness follows the paper's evaluation code: grade the last
``<answer>`` tag with math-verify, then fall back to the paper's normalized
exact match when math-verify rejects it. A non-math judge is a later ticket;
it will implement the same port.
"""

from __future__ import annotations

import re
import string
from typing import Protocol

from cygnus.reward.rules import AnswerExtractor, OutcomeJudge


class CorrectnessJudge(Protocol):
    """Boundary implemented by the math judge and by a future LLM judge."""

    def is_correct(self, gold_answer: str, response: str) -> bool:
        """Return whether the response's final answer matches the gold answer."""


class NormalizedExactMatch:
    """The paper evaluation's normalized exact-match fallback.

    The normalization order follows ``eval_utils.py``: lower case, remove
    punctuation, remove articles, then collapse whitespace.
    """

    ARTICLES = re.compile(r"\b(a|an|the)\b")
    PUNCTUATION = frozenset(string.punctuation)

    def matches(self, prediction: str, ground_truth: str) -> bool:
        return self.normalize(prediction) == self.normalize(ground_truth)

    def normalize(self, text: str) -> str:
        lowered = text.lower()
        without_punctuation = "".join(
            character
            for character in lowered
            if character not in self.PUNCTUATION
        )
        without_articles = self.ARTICLES.sub(" ", without_punctuation)
        return " ".join(without_articles.split())


class MathCorrectnessJudge:
    """Grades the last ``<answer>`` tag as the paper's eval code does."""

    def __init__(
        self,
        answer_extractor: AnswerExtractor,
        outcome_judge: OutcomeJudge,
        normalized_exact_match: NormalizedExactMatch | None = None,
    ) -> None:
        self.answer_extractor = answer_extractor
        self.outcome_judge = outcome_judge
        self.normalized_exact_match = (
            normalized_exact_match or NormalizedExactMatch()
        )

    def is_correct(self, gold_answer: str, response: str) -> bool:
        answer = self.answer_extractor.last_answer(response)
        if answer is None:
            return False
        if self.outcome_judge.is_correct(gold_answer, answer):
            return True
        return self.normalized_exact_match.matches(answer, gold_answer)
