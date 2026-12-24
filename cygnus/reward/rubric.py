"""The fixed rubric and the scoring-request turn.

The rubric is one global English text. Its four checks and their order are a
contract; the reward entry must not rewrite the solve segment.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cygnus.reward.model import RolloutRecord


@dataclass(frozen=True)
class ChatTurn:
    role: str
    content: str


@dataclass(frozen=True)
class ScoringRequest:
    """The new conversation turn that asks for a scoring segment."""

    record: RolloutRecord
    turns: tuple[ChatTurn, ...]

    @property
    def prompt(self) -> str:
        return "\n\n".join(turn.content for turn in self.turns)


class Rubric:
    """The fixed global Math rubric and the scoring request it produces."""

    CHECKS = (
        "Which reasoning steps are you not sure about? Point to the specific places.",
        "Where could the computation be wrong: arithmetic, signs, units, or transcription?",
        "Did you do an independent check? Do the results agree?",
        "Does the final answer answer what the question asks?",
    )
    RULES = (
        "You are evaluating an existing solution, not solving the problem.",
        "Do not modify or rewrite the solution. Do not repeat or continue it either.",
        "The solution may be incomplete or truncated. Evaluate it exactly as given.",
        "State specific uncertainties only. Do not write vague statements.",
    )
    OUTPUT_FORMAT = (
        "Your response must start with <analysis>. Inside <analysis>, answer the "
        "four checks above in order, at most two sentences each. Then write "
        "exactly one <confidence>...</confidence> tag containing a single number "
        "between 0 and 1: your probability that the final answer in the solution "
        "is correct. Do not write anything after the confidence tag."
    )

    def __init__(self, checks: Sequence[str] | None = None) -> None:
        self.checks = tuple(checks) if checks is not None else self.CHECKS

    def text(self) -> str:
        checks = "\n".join(
            f"{index}. {check}" for index, check in enumerate(self.checks, start=1)
        )
        rules = "\n".join(f"- {rule}" for rule in self.RULES)
        return f"Rubric:\n{checks}\n\nRules:\n{rules}"

    def scoring_request(self, record: RolloutRecord) -> ScoringRequest:
        """Build the completion turn appended after the solve conversation."""
        content = (
            "Evaluate the solution to the problem with the rubric below.\n\n"
            f"{self.text()}\n\n"
            "Solution (verbatim, between the markers):\n"
            "<solution>\n"
            f"{record.solve_segment}\n"
            "</solution>\n\n"
            "Output format:\n"
            f"{self.OUTPUT_FORMAT}"
        )
        return ScoringRequest(
            record=record,
            turns=(ChatTurn(role="user", content=content),),
        )


class QaRubric:
    """The fixed global rubric for HotPotQA question answering.

    It keeps the Math rubric's numbering, self-reflection protocol, rules, and
    confidence output protocol. Only the Math computation check is replaced by
    QA checks: evidence entailment, paragraph or entity confusion, and
    contradiction with the provided context.
    """

    CHECKS = (
        "Which reasoning steps are you not sure about? Point to the specific places.",
        "Could the answer be wrong because the supporting information or evidence "
        "does not entail it, because a paragraph or entity was confused, or "
        "because the solution contradicts the provided context?",
        "Did you do an independent check? Do the results agree?",
        "Does the final answer answer what the question asks?",
    )
    RULES = Rubric.RULES
    OUTPUT_FORMAT = Rubric.OUTPUT_FORMAT

    def __init__(self) -> None:
        self.rubric = Rubric(self.CHECKS)

    def text(self) -> str:
        return self.rubric.text()

    def scoring_request(self, record: RolloutRecord) -> ScoringRequest:
        """Build the scoring request with the QA checks and verbatim solution."""
        return self.rubric.scoring_request(record)
