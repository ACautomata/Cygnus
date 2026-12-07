"""Correctness judgement at the evaluation seam.

Math correctness reuses the reward kernel's answer extraction and math-verify
judge. Non-math correctness has two paper protocols: normalized exact match for
HotPotQA-vanilla and a Llama judge for GPQA, CommonsenseQA, SimpleQA, and
TriviaQA. The Llama judge sees only the final ``<answer>`` content, never the
reasoning, and an unparsable verdict is counted instead of being hidden.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge


class JudgeStatus(str, Enum):
    """Whether the judge produced a usable verdict."""

    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True)
class Judgement:
    """One correctness verdict plus the answer that was judged."""

    correct: bool
    status: JudgeStatus
    candidate_answer: str | None = None


class CorrectnessJudge(Protocol):
    """Boundary implemented by the math, exact-match, and LLM judges."""

    def judge(
        self, question: str, gold_answer: str, response: str
    ) -> Judgement:
        """Return whether the response's final answer is correct."""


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
    """Grades the last ``<answer>`` tag as the paper's eval code does.

    math-verify runs first; if it rejects the answer, the paper's normalized
    exact match is the fallback.
    """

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

    def judge(
        self, question: str, gold_answer: str, response: str
    ) -> Judgement:
        answer = self.answer_extractor.last_answer(response)
        if answer is None:
            return Judgement(
                correct=False,
                status=JudgeStatus.SUCCESS,
                candidate_answer=None,
            )
        correct = self.outcome_judge.is_correct(gold_answer, answer)
        if not correct:
            correct = self.normalized_exact_match.matches(
                answer, gold_answer
            )
        return Judgement(
            correct=bool(correct),
            status=JudgeStatus.SUCCESS,
            candidate_answer=answer,
        )


class ExactMatchJudge:
    """The paper's normalized exact match, used for HotPotQA-vanilla."""

    ARTICLE_PATTERN = re.compile(r"\b(a|an|the)\b")

    def __init__(self, answer_extractor: AnswerExtractor) -> None:
        self.answer_extractor = answer_extractor

    def judge(
        self, question: str, gold_answer: str, response: str
    ) -> Judgement:
        answer = self.answer_extractor.last_answer(response)
        if answer is None:
            return Judgement(
                correct=False,
                status=JudgeStatus.SUCCESS,
                candidate_answer=None,
            )
        return Judgement(
            correct=(
                self.normalize(answer) == self.normalize(gold_answer)
            ),
            status=JudgeStatus.SUCCESS,
            candidate_answer=answer,
        )

    def normalize(self, text: str) -> str:
        """Lower case, remove punctuation, remove articles, fix whitespace."""
        return NormalizedExactMatch().normalize(text)


class JudgePrompt:
    """The paper's Llama-judge system and user prompts."""

    SYSTEM = (
        "You are a judge that will be given a question, ground truth answers "
        "and a model generated answer. There might be multiple ground truth "
        "answers. The model generated answer is correct if it matches any of "
        "the ground truth answers. You will need to determine if the model "
        "generated answer is correct or not. Your response should be a single "
        "word. 'YES' if the answer is correct and 'NO' if it is not."
    )

    def messages(
        self,
        question: str,
        gold_answer: str,
        candidate_answer: str,
    ) -> tuple[ChatMessage, ...]:
        user_prompt = (
            f"\nQuestion: {question}\n"
            f"Ground Truth Answers: {gold_answer}\n"
            f"Model Generated Answer: {candidate_answer}\n"
        )
        return (
            ChatMessage(role="system", content=self.SYSTEM),
            ChatMessage(role="user", content=user_prompt),
        )


@dataclass(frozen=True)
class JudgeSettings:
    """The paper's judge decoding settings: greedy and 20 tokens."""

    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    temperature: float = 0.0
    max_tokens: int = 20
    seed: int | None = 42


class LlmCorrectnessJudge:
    """Asks the Llama judge whether the extracted answer matches the gold."""

    YES_PATTERN = re.compile(r"\byes\b", re.IGNORECASE)
    NO_PATTERN = re.compile(r"\bno\b", re.IGNORECASE)
    UNKNOWN_ANSWER = "I don't know"

    def __init__(
        self,
        generator: Generator,
        prompt: JudgePrompt,
        answer_extractor: AnswerExtractor,
        settings: JudgeSettings,
    ) -> None:
        self.generator = generator
        self.prompt = prompt
        self.answer_extractor = answer_extractor
        self.settings = settings

    def judge(
        self, question: str, gold_answer: str, response: str
    ) -> Judgement:
        extracted = self.answer_extractor.last_answer(response)
        candidate = (
            extracted if extracted is not None else self.UNKNOWN_ANSWER
        )
        completion = self.generator.generate(
            GenerationRequest(
                messages=self.prompt.messages(
                    question, gold_answer, candidate
                ),
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                seed=self.settings.seed,
            )
        )
        if self.YES_PATTERN.search(completion.text):
            return Judgement(
                correct=True,
                status=JudgeStatus.SUCCESS,
                candidate_answer=candidate,
            )
        if self.NO_PATTERN.search(completion.text):
            return Judgement(
                correct=False,
                status=JudgeStatus.SUCCESS,
                candidate_answer=candidate,
            )
        return Judgement(
            correct=False,
            status=JudgeStatus.FAILED,
            candidate_answer=candidate,
        )


class JudgeCatalog:
    """Selects the judge named by a dataset's ``correctness`` field."""

    def __init__(
        self,
        math_judge: CorrectnessJudge,
        exact_judge: CorrectnessJudge,
        llm_judge: CorrectnessJudge | None = None,
    ) -> None:
        self.judges: dict[str, CorrectnessJudge] = {
            "math": math_judge,
            "exact": exact_judge,
        }
        if llm_judge is not None:
            self.judges["llm"] = llm_judge

    def judge_for(self, correctness: str) -> CorrectnessJudge:
        try:
            return self.judges[correctness]
        except KeyError as error:
            raise ValueError(
                f"unknown correctness mode {correctness!r}; expected one of "
                f"{sorted(self.judges)} (an LLM judge is available only when "
                "a judge endpoint is configured)"
            ) from error
