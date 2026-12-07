"""Scorer port and the requests the reward entry sends across it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cygnus.reward.model import RolloutRecord
from cygnus.reward.rubric import ScoringRequest


@dataclass(frozen=True)
class ReaskRequest:
    """The paper's after-the-fact confidence question for one rollout."""

    record: RolloutRecord
    previous_response: str
    prompt: str


class Scorer(Protocol):
    """Boundary implemented by the policy-serving adapter and by test fakes."""

    def score(self, request: ScoringRequest) -> str:
        """Return the scoring segment for the rollout."""

    def reask(self, request: ReaskRequest) -> str:
        """Return the response to the after-the-fact confidence question."""
