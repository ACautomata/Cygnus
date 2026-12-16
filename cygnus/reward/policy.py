"""Domain policies pairing a global rubric with an outcome-judging rule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cygnus.reward.model import RewardDomain, RolloutRecord
from cygnus.reward.rubric import QaRubric, Rubric, ScoringRequest
from cygnus.reward.rules import NormalizedExactMatchJudge, OutcomeJudge


class RubricPolicy(Protocol):
    """Builds the scoring-segment request for one rollout."""

    def scoring_request(self, record: RolloutRecord) -> ScoringRequest:
        """Return the scoring request appended after the solve segment."""


class OutcomePolicy(Protocol):
    """Grades an extracted final answer against the gold answer."""

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        """Return whether ``answer`` is correct for ``gold_answer``."""


@dataclass(frozen=True)
class DomainPolicy:
    """The rubric and outcome judge used together for one domain."""

    rubric: RubricPolicy
    outcome_judge: OutcomePolicy


class DomainPolicyCatalog:
    """Resolves a ``RewardDomain`` to its kernel rubric and outcome judge."""

    def for_domain(self, domain: RewardDomain | str) -> DomainPolicy:
        try:
            resolved = RewardDomain(domain)
        except ValueError as error:
            supported = ", ".join(repr(item.value) for item in RewardDomain)
            raise ValueError(
                f"unknown reward domain {domain!r}; expected one of {supported}"
            ) from error
        if resolved is RewardDomain.MATH:
            return DomainPolicy(
                rubric=Rubric(),
                outcome_judge=OutcomeJudge(),
            )
        if resolved is RewardDomain.QA:
            return DomainPolicy(
                rubric=QaRubric(),
                outcome_judge=NormalizedExactMatchJudge(),
            )
        raise ValueError(f"unsupported reward domain: {resolved!r}")
