"""The versioned reflective rubric and the scoring training gate.

``ReflectiveRubric`` owns the rubric-rlcr-st scoring request: one system
context owned by the rubric plus one user message. The user message carries
the original question, the complete solve segment, the four reflective checks, and the output protocol. The
request is versioned and hashed so training and evaluation can identify the
exact instructions that produced a confidence.

``ScoringTrainingGate`` decides whether one scoring segment enters the scoring
loss. Accepted segments receive the pure Brier term; rejected segments receive
zero reward and a zero loss mask with a distinguishable reason. The gate never
re-asks and never imputes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.model import RolloutRecord
from cygnus.reward.prompt_hash import RequestPromptHash
from cygnus.reward.rubric import ChatTurn
from cygnus.reward.formula import RewardFormula


@dataclass(frozen=True)
class ReflectiveScoringRequest:
    """The complete versioned scoring request for one rollout."""

    record: RolloutRecord
    turns: tuple[ChatTurn, ...]
    version: str
    prompt_hash: str
    confidence_target: str


class ReflectiveRubric:
    """The versioned reflective rubric and the single-user scoring request."""

    VERSION = "reflective-v2"
    SYSTEM_PROMPT = (
        "You are a careful assistant assessing a provided solution. Use the "
        "checks and output protocol in the user message. Your response is one "
        "<analysis>...</analysis> block followed by exactly one "
        "<confidence>...</confidence> tag."
    )
    CONFIDENCE_TARGET = (
        "the probability that the final answer in the solution correctly "
        "answers the original problem"
    )
    CHECKS = (
        "Uncertain reasoning: identify the specific reasoning steps you are "
        "unsure about, and explain how that uncertainty changes the "
        "probability that the final answer is correct.",
        "Calculation fidelity: check the arithmetic, signs, units, and "
        "transcription in the solution, and explain how any error you find "
        "changes the probability that the final answer is correct.",
        "Independent verification: verify the final answer by an independent "
        "method, and explain how the result of that check changes the "
        "probability that the final answer is correct.",
        "Answer alignment: check that the final answer directly answers the "
        "original question, and explain how that alignment changes the "
        "probability that the final answer is correct.",
    )
    OUTPUT_FORMAT = (
        "Start the analysis directly with <analysis>: write one "
        "<analysis>...</analysis> block containing exactly four numbered "
        "items, 1. through 4., in the order of the checks above, with at most "
        "two sentences per item. Then write exactly one "
        "<confidence>...</confidence> tag containing a single finite number "
        "between 0 and 1: "
        f"{CONFIDENCE_TARGET}. End your response immediately after the closing "
        "</confidence> tag."
    )

    def request(self, record: RolloutRecord) -> ReflectiveScoringRequest:
        """Build the independent scoring context and single user request.

        The solve segment's system prompt belongs to a different output
        protocol. Inheriting it asks one response to be both a solve and a
        scoring segment, so this request owns its scoring system context.
        """
        checks = "\n".join(
            f"{index}. {check}" for index, check in enumerate(self.CHECKS, start=1)
        )
        content = (
            "Assess the solution below and report how likely its final answer "
            "is to be correct.\n\n"
            "Original question:\n"
            f"{record.question}\n\n"
            "Complete solution (verbatim):\n"
            "<solution>\n"
            f"{record.solve_segment}\n"
            "</solution>\n\n"
            "Reflective checks:\n"
            f"{checks}\n\n"
            "Output protocol:\n"
            f"{self.OUTPUT_FORMAT}"
        )
        turns = (
            ChatTurn(role="system", content=self.SYSTEM_PROMPT),
            ChatTurn(role="user", content=content),
        )
        return ReflectiveScoringRequest(
            record=record,
            turns=turns,
            version=self.VERSION,
            prompt_hash=self.prompt_hash(turns),
            confidence_target=self.CONFIDENCE_TARGET,
        )

    @staticmethod
    def prompt_hash(turns: tuple[ChatTurn, ...]) -> str:
        """Hash the complete request, including the system context."""
        return RequestPromptHash().messages(turns)

    def template_hash(self) -> str:
        """Hash the versioned rubric template without per-rollout content.

        The per-request hash covers the question and solve segment too, so a
        run records this template hash as its prompt provenance while each
        scoring trajectory records its request hash.
        """
        return RequestPromptHash().payload(
            {
                "version": self.VERSION,
                "system_prompt": self.SYSTEM_PROMPT,
                "confidence_target": self.CONFIDENCE_TARGET,
                "checks": list(self.CHECKS),
                "output_format": self.OUTPUT_FORMAT,
            }
        )


class ScoringGateFailure(str, Enum):
    """Why a scoring segment did not pass the scoring training gate."""

    TRUNCATED = "truncated"
    MISSING_ANALYSIS = "missing_analysis"
    DUPLICATE_ANALYSIS = "duplicate_analysis"
    LEADING_CONTENT = "leading_content"
    MISSING_NUMBERED_CHECKS = "missing_numbered_checks"
    MISSING_CONFIDENCE = "missing_confidence"
    DUPLICATE_CONFIDENCE = "duplicate_confidence"
    MISPLACED_CONFIDENCE = "misplaced_confidence"
    UNEXPECTED_CONTENT = "unexpected_content"
    NONNUMERIC_CONFIDENCE = "nonnumeric_confidence"
    NONFINITE_CONFIDENCE = "nonfinite_confidence"
    OUT_OF_RANGE_CONFIDENCE = "out_of_range_confidence"
    TRAILING_CONTENT = "trailing_content"


@dataclass(frozen=True)
class ScoringGateJudgement:
    """The gate's protocol decision without the outcome-dependent reward."""

    accepted: bool
    confidence: float | None
    failure_reason: ScoringGateFailure | None
    truncated: bool
    stripped_leading_think: bool = False


@dataclass(frozen=True)
class ScoringGateVerdict:
    """The scoring training gate's decision for one scoring segment."""

    accepted: bool
    reward: float
    loss_mask: int
    confidence: float | None
    failure_reason: ScoringGateFailure | None
    truncated: bool
    stripped_leading_think: bool = False


class ScoringTrainingGate:
    """Decides whether one scoring segment enters the scoring loss.

    Accepted segments receive the pure Brier term ``1 - (outcome - q) ** 2``
    and a loss mask of 1. Rejected segments receive reward 0 and loss mask 0
    with a distinguishable failure reason. The gate never re-asks and never
    imputes a confidence.
    """

    ANALYSIS_OPEN = "<analysis>"
    ANALYSIS_CLOSE = "</analysis>"
    THINK_OPEN = "<" + "think" + ">"
    THINK_CLOSE = "</" + "think" + ">"
    CONFIDENCE_PATTERN = re.compile(
        r"<confidence>(.*?)</confidence>", re.DOTALL | re.MULTILINE
    )
    NUMBERED_ITEM_PATTERN = re.compile(r"(?m)^\s*(\d+)\.\s")

    def __init__(self, reward_formula: RewardFormula | None = None) -> None:
        self.reward_formula = reward_formula or RewardFormula()

    def judge(
        self, response_text: str, *, truncated: bool
    ) -> ScoringGateJudgement:
        """Decide protocol acceptance without needing the solve outcome."""
        text, stripped_leading_think = self._strip_leading_think(response_text)
        confidence = self._best_effort_confidence(text)
        failure = self._failure(text)
        if truncated:
            failure = ScoringGateFailure.TRUNCATED
        if failure is not None:
            return ScoringGateJudgement(
                accepted=False,
                confidence=confidence,
                failure_reason=failure,
                truncated=truncated,
                stripped_leading_think=stripped_leading_think,
            )
        assert confidence is not None
        return ScoringGateJudgement(
            accepted=True,
            confidence=confidence,
            failure_reason=None,
            truncated=False,
            stripped_leading_think=stripped_leading_think,
        )

    @check(
        Lean(project="cygnus", module="Frontier.Layers.Protocol", theorem="Frontier.rewardOf_true"),
        relation=Relation(
            id="confidence.scoring_term",
            property="Only the unweighted Brier component is used for accepted scoring.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], accepted and not truncated"),),
            mapping={"c": "outcome", "q": "judgement.confidence"},
            tests=(
                "tests/reward/test_reflective.py::TestScoringTrainingGate::test_accepted_scoring_segment_reward_matches_brier_formula_for_low_confidence",
                "tests/reward/test_reflective.py::TestScoringTrainingGate::test_truncated_scoring_segment_is_rejected_even_when_content_parses",
            ),
        ),
    )
    def evaluate(
        self, response_text: str, *, outcome: int, truncated: bool
    ) -> ScoringGateVerdict:
        """Judge one scoring segment against the output protocol."""
        judgement = self.judge(response_text, truncated=truncated)
        if not judgement.accepted:
            return ScoringGateVerdict(
                accepted=False,
                reward=0.0,
                loss_mask=0,
                confidence=judgement.confidence,
                failure_reason=judgement.failure_reason,
                truncated=judgement.truncated,
                stripped_leading_think=judgement.stripped_leading_think,
            )
        assert judgement.confidence is not None
        return ScoringGateVerdict(
            accepted=True,
            reward=self.reward_formula.brier_term(
                outcome, judgement.confidence
            ),
            loss_mask=1,
            confidence=judgement.confidence,
            failure_reason=None,
            truncated=False,
            stripped_leading_think=judgement.stripped_leading_think,
        )

    def _strip_leading_think(self, text: str) -> tuple[str, bool]:
        """Strip one leading ``<think>...</think>`` block when present.

        Reused dataset system prompts ask the policy to think before it
        answers, so a real scoring segment can open with a think block. Only a
        complete think block at the very start is stripped; the remaining text
        still goes through the full output protocol.
        """
        leading = text.lstrip()
        if not leading.startswith(self.THINK_OPEN):
            return text, False
        close = leading.find(self.THINK_CLOSE, len(self.THINK_OPEN))
        if close < 0:
            return text, False
        return leading[close + len(self.THINK_CLOSE) :], True

    def _failure(self, text: str) -> ScoringGateFailure | None:
        analysis_start = text.find(self.ANALYSIS_OPEN)
        if analysis_start < 0:
            return ScoringGateFailure.MISSING_ANALYSIS
        if text.count(self.ANALYSIS_OPEN) > 1:
            return ScoringGateFailure.DUPLICATE_ANALYSIS
        if text[:analysis_start].strip():
            return ScoringGateFailure.LEADING_CONTENT
        body_start = analysis_start + len(self.ANALYSIS_OPEN)
        analysis_end = text.find(self.ANALYSIS_CLOSE, body_start)
        if analysis_end < 0:
            return ScoringGateFailure.MISSING_ANALYSIS
        body = text[body_start:analysis_end]
        if not self._has_numbered_checks(body):
            return ScoringGateFailure.MISSING_NUMBERED_CHECKS
        matches = list(self.CONFIDENCE_PATTERN.finditer(text))
        if not matches:
            return ScoringGateFailure.MISSING_CONFIDENCE
        if len(matches) > 1:
            return ScoringGateFailure.DUPLICATE_CONFIDENCE
        match = matches[0]
        content_end = analysis_end + len(self.ANALYSIS_CLOSE)
        if match.start() < content_end:
            return ScoringGateFailure.MISPLACED_CONFIDENCE
        if text[content_end : match.start()].strip():
            return ScoringGateFailure.UNEXPECTED_CONTENT
        if text[match.end() :].strip():
            return ScoringGateFailure.TRAILING_CONTENT
        raw = match.group(1).strip()
        try:
            value = float(raw)
        except ValueError:
            return ScoringGateFailure.NONNUMERIC_CONFIDENCE
        if not math.isfinite(value):
            return ScoringGateFailure.NONFINITE_CONFIDENCE
        if not 0.0 <= value <= 1.0:
            return ScoringGateFailure.OUT_OF_RANGE_CONFIDENCE
        return None

    def _has_numbered_checks(self, body: str) -> bool:
        numbers = [int(match.group(1)) for match in self.NUMBERED_ITEM_PATTERN.finditer(body)]
        expected = iter((1, 2, 3, 4))
        target = next(expected, None)
        for number in numbers:
            if number == target:
                target = next(expected, None)
                if target is None:
                    return True
        return False

    def _best_effort_confidence(self, text: str) -> float | None:
        matches = list(self.CONFIDENCE_PATTERN.finditer(text))
        if len(matches) != 1:
            return None
        try:
            value = float(matches[0].group(1).strip())
        except ValueError:
            return None
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return None
        return value
