"""Correctness judgement at the evaluation seam.

Math correctness reuses the reward kernel's answer extraction and math-verify
judge. A non-math judge is a later ticket; it will implement the same port.
"""

from __future__ import annotations

from typing import Protocol

from cygnus.reward.rules import AnswerExtractor, OutcomeJudge


class CorrectnessJudge(Protocol):
    """Boundary implemented by the math judge and by a future LLM judge."""

    def is_correct(self, gold_answer: str, response: str) -> bool:
        """Return whether the response's final answer matches the gold answer."""


class MathCorrectnessJudge:
    """Grades the last ``<answer>`` tag with math-verify."""

    def __init__(
        self,
        answer_extractor: AnswerExtractor,
        outcome_judge: OutcomeJudge,
    ) -> None:
        self.answer_extractor = answer_extractor
        self.outcome_judge = outcome_judge

    def is_correct(self, gold_answer: str, response: str) -> bool:
        answer = self.answer_extractor.last_answer(response)
        if answer is None:
            return False
        return self.outcome_judge.is_correct(gold_answer, answer)
