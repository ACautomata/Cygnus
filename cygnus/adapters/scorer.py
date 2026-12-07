"""OpenAI-compatible scorer adapter for the rubric scoring segment.

The adapter turns the kernel's ``ScoringRequest`` into a chat completion on the
same policy endpoint that produced the solve segment. It builds no rubric text
and applies no parsing rule of its own: ``cygnus.reward.rubric`` supplies the
turn and ``cygnus.reward.parse`` owns the confidence rules.
"""

from __future__ import annotations

from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.adapters.prompts import EvalPrompt
from cygnus.reward.rubric import ScoringRequest
from cygnus.reward.scorer import ReaskRequest


class OpenAICompatibleScorer:
    """Generates the scoring segment and the one allowed re-ask greedily."""

    def __init__(
        self,
        generator: Generator,
        prompt: EvalPrompt,
        max_tokens: int = 512,
        reask_max_tokens: int = 20,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> None:
        self.generator = generator
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.reask_max_tokens = reask_max_tokens
        self.temperature = temperature
        self.seed = seed

    def score(self, request: ScoringRequest) -> str:
        """Return one greedy scoring-segment completion."""
        messages = self.conversation(request) + tuple(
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

    def reask(self, request: ReaskRequest) -> str:
        """Return the answer to the paper's after-the-fact question.

        The conversation ends with the question as a user turn, so the
        request generates a fresh assistant turn — the same shape the
        training path (``ScoringSegmentRunner._reask_messages``) builds.
        """
        messages = self.conversation(request) + (
            ChatMessage(role="assistant", content=request.previous_response),
            ChatMessage(role="user", content=request.prompt),
        )
        return self.generator.generate(
            GenerationRequest(
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.reask_max_tokens,
                seed=self.seed,
            )
        ).text

    def conversation(
        self, request: ScoringRequest | ReaskRequest
    ) -> tuple[ChatMessage, ...]:
        """Build the solve conversation that precedes the scoring turn."""
        return self.prompt.messages(request.record.question) + (
            ChatMessage(
                role="assistant", content=request.record.solve_segment
            ),
        )
