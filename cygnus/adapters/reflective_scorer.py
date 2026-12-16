"""Single-user scorer adapter for the rubric-rlcr-st reflective request.

The adapter sends the request's turns exactly as the kernel built them: the
system context plus one user message. It adds no assistant history and no
re-ask, so the solve segment appears once and the request is byte-identical to
the training request.
"""

from __future__ import annotations

from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.reward.reflective import ReflectiveScoringRequest


class ReflectiveScorer:
    """Generates the scoring segment for one reflective scoring request."""

    def __init__(
        self,
        generator: Generator,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> None:
        self.generator = generator
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = seed

    def score(self, request: ReflectiveScoringRequest) -> str:
        """Return one completion for the request's turns, unchanged."""
        messages = tuple(
            ChatMessage(role=turn.role, content=turn.content)
            for turn in request.turns
        )
        return self.generator.generate(
            GenerationRequest(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                seed=self.seed,
            )
        ).text
