"""Versioned requests for the fixed-checkpoint old/new rubric comparison.

The original :class:`Rubric` remains byte-for-byte unchanged. Its single-user
comparison adaptation is a separate request builder, so this diagnostic cannot
change the old training arm or its assistant-history scoring conversation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cygnus.reward.model import RolloutRecord
from cygnus.reward.prompt_hash import RequestPromptHash
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.reward.rubric import ChatTurn, Rubric


@dataclass(frozen=True)
class PromptComparisonRequest:
    """One complete request and the prompt version that produced it."""

    prompt_version: str
    turns: tuple[ChatTurn, ...]
    prompt_hash: str


class ComparisonPromptBuilder(Protocol):
    """Builds one request with the context owned by that prompt version."""

    def build(self, record: RolloutRecord, **kwargs: str) -> PromptComparisonRequest:
        """Return the full request and its versioned provenance."""


class LegacySingleUserRubricBuilder:
    """Adapts the frozen original rubric to one self-contained user turn."""

    VERSION = "legacy-single-user-v1"

    def __init__(self, rubric: Rubric | None = None) -> None:
        self.rubric = rubric or Rubric()

    def build(
        self, record: RolloutRecord, *, system_prompt: str
    ) -> PromptComparisonRequest:
        content = (
            "Evaluate the solution to the original problem with the rubric below.\n\n"
            "Original question:\n"
            f"{record.question}\n\n"
            f"{self.rubric.text()}\n\n"
            "Solution (verbatim, between the markers):\n"
            "<solution>\n"
            f"{record.solve_segment}\n"
            "</solution>\n\n"
            "Output format:\n"
            f"{self.rubric.OUTPUT_FORMAT}"
        )
        turns = (
            ChatTurn(role="system", content=system_prompt),
            ChatTurn(role="user", content=content),
        )
        return PromptComparisonRequest(
            prompt_version=self.VERSION,
            turns=turns,
            prompt_hash=RequestPromptHash().messages(turns),
        )


class ReflectiveRubricComparisonBuilder:
    """Reuses the training-time reflective request without rewriting it."""

    def __init__(self, rubric: ReflectiveRubric | None = None) -> None:
        self.rubric = rubric or ReflectiveRubric()

    def build(self, record: RolloutRecord) -> PromptComparisonRequest:
        request = self.rubric.request(record)
        return PromptComparisonRequest(
            prompt_version=request.version,
            turns=request.turns,
            prompt_hash=request.prompt_hash,
        )


class RubricComparisonPromptCatalog:
    """The fixed old-then-new prompt pair used by the comparison."""

    def __init__(
        self,
        legacy: ComparisonPromptBuilder | None = None,
        reflective: ComparisonPromptBuilder | None = None,
    ) -> None:
        self.builders = (
            legacy or LegacySingleUserRubricBuilder(),
            reflective or ReflectiveRubricComparisonBuilder(),
        )

    def build(
        self, record: RolloutRecord, system_prompt: str
    ) -> tuple[PromptComparisonRequest, ...]:
        legacy, reflective = self.builders
        return legacy.build(record, system_prompt=system_prompt), reflective.build(record)
