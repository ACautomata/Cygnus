"""The two confidence request paths for rubric-rlcr-st evaluation.

Both paths ask for the same confidence target: the probability that the final
answer in a supplied solve segment correctly answers the original problem.
They differ only in how the request is phrased and structured:

- ``training_prompt`` reproduces the training-time scoring request verbatim.
  Ticket #144 supplies an injectable placeholder builder; the versioned
  reflective rubric is wired in by the report ticket.
- ``user_followup`` continues the saved solve conversation with one natural
  language user turn. It omits the four-check rubric, allows brief
  evidence-based self-inspection, and requires one terminal confidence tag.

Evaluation never re-asks or imputes: a response either yields one strict
confidence in ``[0, 1]`` or an explicit parse failure with a distinct reason.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence

from cygnus.reward.model import RolloutRecord
from cygnus.reward.rubric import ChatTurn

CONFIDENCE_TARGET = (
    "The probability that the final answer in the supplied solution correctly "
    "answers the original problem."
)


def prompt_hash(messages: Sequence[ChatTurn]) -> str:
    """Hash a complete message list with the shared canonical JSON algorithm."""
    payload = [
        {"role": turn.role, "content": turn.content} for turn in messages
    ]
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ConfidenceRequestPath(str, Enum):
    """Which request path produced one confidence."""

    TRAINING_PROMPT = "training_prompt"
    USER_FOLLOWUP = "user_followup"


@dataclass(frozen=True)
class ConfidenceRequest:
    """One complete confidence request plus its provenance."""

    path: ConfidenceRequestPath
    messages: tuple[ChatTurn, ...]
    rubric_version: str | None
    prompt_hash: str
    confidence_target: str


class TrainingPromptRequestBuilder(Protocol):
    """Builds the training-time scoring request for one solve segment."""

    def build(
        self, record: RolloutRecord, system_prompt: str
    ) -> ConfidenceRequest:
        """Return the training-prompt confidence request."""


class PlaceholderTrainingPromptBuilder:
    """Stand-in training-prompt request used until the reflective rubric lands.

    It keeps the training request shape: one user message with the assessment
    task, the original question, the complete solve segment, and the output
    protocol, and never includes the gold answer.
    """

    VERSION = "training-prompt-placeholder-v1"

    def build(
        self, record: RolloutRecord, system_prompt: str
    ) -> ConfidenceRequest:
        content = (
            "Assess whether the final answer in the solution below is correct "
            "for the original problem, and report your confidence.\n\n"
            f"Original question:\n{record.question}\n\n"
            "Complete solution (verbatim):\n"
            f"{record.solve_segment}\n\n"
            "Output protocol:\n"
            "Write a short analysis, then write exactly one "
            "<confidence>...</confidence> tag containing a single number "
            f"between 0 and 1: {CONFIDENCE_TARGET} "
            "Write nothing after the confidence tag."
        )
        messages = (
            ChatTurn(role="system", content=system_prompt),
            ChatTurn(role="user", content=content),
        )
        return ConfidenceRequest(
            path=ConfidenceRequestPath.TRAINING_PROMPT,
            messages=messages,
            rubric_version=self.VERSION,
            prompt_hash=prompt_hash(messages),
            confidence_target=CONFIDENCE_TARGET,
        )


USER_FOLLOWUP_INSTRUCTION = (
    "Before we finish, please estimate how likely it is that the final answer "
    "in your previous response is correct for the original problem. You may "
    "briefly inspect the evidence in your previous response. Reply with a "
    "short explanation and end with exactly one <confidence>...</confidence> "
    "tag containing a single number between 0 and 1: the probability that "
    "your previous final answer is correct. Do not solve the problem again, "
    "do not change your previous answer, and write nothing after the "
    "confidence tag."
)


def build_user_followup_request(
    record: RolloutRecord, system_prompt: str
) -> ConfidenceRequest:
    """Build the natural-language user follow-up confidence request."""
    messages = (
        ChatTurn(role="system", content=system_prompt),
        ChatTurn(role="user", content=record.question),
        ChatTurn(role="assistant", content=record.solve_segment),
        ChatTurn(role="user", content=USER_FOLLOWUP_INSTRUCTION),
    )
    return ConfidenceRequest(
        path=ConfidenceRequestPath.USER_FOLLOWUP,
        messages=messages,
        rubric_version=None,
        prompt_hash=prompt_hash(messages),
        confidence_target=CONFIDENCE_TARGET,
    )


class ConfidenceParseFailure(str, Enum):
    """Why a strict confidence parse did not yield a usable value."""

    MISSING_CONFIDENCE = "missing_confidence"
    DUPLICATE_CONFIDENCE = "duplicate_confidence"
    TRAILING_CONTENT = "trailing_content"
    NONNUMERIC_CONFIDENCE = "nonnumeric_confidence"
    NONFINITE_CONFIDENCE = "nonfinite_confidence"
    OUT_OF_RANGE_CONFIDENCE = "out_of_range_confidence"


@dataclass(frozen=True)
class StrictConfidenceParse:
    """One strict parse result: a confidence or a distinguishable failure."""

    confidence: float | None
    failure: ConfidenceParseFailure | None

    @property
    def accepted(self) -> bool:
        return self.confidence is not None


class StrictConfidenceParser:
    """Reads exactly one terminal ``<confidence>`` tag in ``[0, 1]``.

    Unlike the paper's kernel parser, this never rescales a 0-to-100 number,
    never reads a partial match, and never accepts content after the tag.
    """

    CONFIDENCE_TAG_PATTERN = re.compile(
        r"<confidence>(.*?)</confidence>", re.DOTALL | re.MULTILINE
    )
    NUMBER_PATTERN = re.compile(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    )
    NONFINITE_WORDS = frozenset(
        {
            "nan",
            "+nan",
            "-nan",
            "inf",
            "+inf",
            "-inf",
            "infinity",
            "+infinity",
            "-infinity",
        }
    )

    def parse(self, text: str) -> StrictConfidenceParse:
        matches = self.CONFIDENCE_TAG_PATTERN.findall(text)
        if not matches:
            return self._failure(ConfidenceParseFailure.MISSING_CONFIDENCE)
        if len(matches) > 1:
            return self._failure(ConfidenceParseFailure.DUPLICATE_CONFIDENCE)

        tag_end = self.CONFIDENCE_TAG_PATTERN.search(text).end()
        if text[tag_end:].strip():
            return self._failure(ConfidenceParseFailure.TRAILING_CONTENT)

        raw = matches[0].strip()
        if not raw:
            return self._failure(ConfidenceParseFailure.NONNUMERIC_CONFIDENCE)
        if raw.lower() in self.NONFINITE_WORDS:
            return self._failure(ConfidenceParseFailure.NONFINITE_CONFIDENCE)
        if self.NUMBER_PATTERN.fullmatch(raw) is None:
            return self._failure(ConfidenceParseFailure.NONNUMERIC_CONFIDENCE)

        value = float(raw)
        if not math.isfinite(value):
            return self._failure(ConfidenceParseFailure.NONFINITE_CONFIDENCE)
        if value < 0.0 or value > 1.0:
            return self._failure(ConfidenceParseFailure.OUT_OF_RANGE_CONFIDENCE)
        return StrictConfidenceParse(confidence=value, failure=None)

    @staticmethod
    def _failure(failure: ConfidenceParseFailure) -> StrictConfidenceParse:
        return StrictConfidenceParse(confidence=None, failure=failure)


def parse_strict_confidence(text: str) -> StrictConfidenceParse:
    """Module-level shorthand for one strict confidence parse."""
    return StrictConfidenceParser().parse(text)
