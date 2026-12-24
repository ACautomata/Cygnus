"""Generation of the rubric scoring segment around an injected LLM client.

The runner is framework-free: the production agent loop supplies a tokenizer
adapter and a rollout-server generator adapter; tests supply deterministic
doubles. Each rollout gets one greedy scoring generation, and a parse failure
gets exactly one greedy re-ask with the paper's after-the-fact question.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.policy import RubricPolicy


@dataclass(frozen=True)
class TextGeneration:
    """One text completion returned by the policy rollout server."""

    text: str
    token_ids: tuple[int, ...]
    stop_reason: str | None = None
    weight_step: int | None = None
    logprobs: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ScoringSegmentConfig:
    """Limits and decoding parameters of the scoring segment."""

    max_tokens: int = 512
    reask_max_tokens: int = 20
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1


@dataclass(frozen=True)
class ScoringSegmentResult:
    """What the scoring segment produced and how long it took."""

    score_text: str
    reask_text: str
    confidence: float | None
    parse_status: ParseStatus
    scoring_elapsed_s: float
    scoring_generate_s: float
    reask_generate_s: float
    scoring_prompt_tokens: int
    scoring_completion_tokens: int
    weight_step: int | None = None
    reask_weight_step: int | None = None
    confidence_initial: float | None = None
    scoring_response_tokens: int = 0
    reask_response_tokens: int = 0
    scoring_finish_reason: str | None = None
    reask_finish_reason: str | None = None


class ChatTokenizer(Protocol):
    """Port for chat-template tokenization and text decoding."""

    def tokenize(self, messages: Sequence[Mapping[str, str]]) -> list[int]:
        """Apply the chat template with a generation prompt and tokenize."""

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token ids into text."""


class TextGenerator(Protocol):
    """Port for one text completion on the policy rollout server."""

    async def generate(
        self, prompt_ids: Sequence[int], sampling_params: Mapping[str, Any]
    ) -> TextGeneration:
        """Generate one completion with the given token-in, token-out prompt."""


class ScoringSegmentRunner:
    """Builds the scoring conversation, generates, parses, and re-asks once."""

    def __init__(
        self,
        template: ChatTokenizer,
        generator: TextGenerator,
        parser: ConfidenceParser,
        rubric: RubricPolicy,
        config: ScoringSegmentConfig,
        clock: Any = time.perf_counter,
    ) -> None:
        self.template = template
        self.generator = generator
        self.parser = parser
        self.rubric = rubric
        self.config = config
        self.clock = clock

    async def score(
        self,
        messages: Sequence[Mapping[str, str]],
        record: RolloutRecord,
    ) -> ScoringSegmentResult:
        """Generate one scoring segment and, on failure, one re-ask."""
        start = self.clock()
        scoring_messages = self._scoring_messages(messages, record)
        prompt_ids = self.template.tokenize(scoring_messages)
        generation_start = self.clock()
        first = await self.generator.generate(
            prompt_ids, self._sampling_params(self.config.max_tokens)
        )
        generation_end = self.clock()
        confidence = self.parser.parse(first.text)
        if confidence is not None:
            end = self.clock()
            return ScoringSegmentResult(
                score_text=first.text,
                reask_text="",
                confidence=confidence,
                parse_status=ParseStatus.SUCCESS,
                scoring_elapsed_s=end - start,
                scoring_generate_s=generation_end - generation_start,
                reask_generate_s=0.0,
                scoring_prompt_tokens=len(prompt_ids),
                scoring_completion_tokens=len(first.token_ids),
                weight_step=first.weight_step,
                confidence_initial=confidence,
                scoring_response_tokens=len(first.token_ids),
                scoring_finish_reason=first.stop_reason,
            )

        reask_messages = self._reask_messages(scoring_messages, first.text)
        reask_prompt_ids = self.template.tokenize(reask_messages)
        reask_start = self.clock()
        second = await self.generator.generate(
            reask_prompt_ids,
            self._sampling_params(self.config.reask_max_tokens),
        )
        reask_end = self.clock()
        reask_confidence = self.parser.parse_reask(second.text)
        status = (
            ParseStatus.REASKED_SUCCESS
            if reask_confidence is not None
            else ParseStatus.FAILED
        )
        end = self.clock()
        return ScoringSegmentResult(
            score_text=first.text,
            reask_text=second.text,
            confidence=reask_confidence,
            parse_status=status,
            scoring_elapsed_s=end - start,
            scoring_generate_s=(generation_end - generation_start)
            + (reask_end - reask_start),
            reask_generate_s=reask_end - reask_start,
            scoring_prompt_tokens=len(reask_prompt_ids),
            scoring_completion_tokens=len(first.token_ids)
            + len(second.token_ids),
            weight_step=first.weight_step,
            reask_weight_step=second.weight_step,
            confidence_initial=None,
            scoring_response_tokens=len(first.token_ids),
            reask_response_tokens=len(second.token_ids),
            scoring_finish_reason=first.stop_reason,
            reask_finish_reason=second.stop_reason,
        )

    def _scoring_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        record: RolloutRecord,
    ) -> list[dict[str, str]]:
        conversation = [dict(message) for message in messages]
        conversation.append(
            {"role": "assistant", "content": record.solve_segment}
        )
        request = self.rubric.scoring_request(record)
        for turn in request.turns:
            conversation.append({"role": turn.role, "content": turn.content})
        return conversation

    def _reask_messages(
        self,
        scoring_messages: Sequence[Mapping[str, str]],
        score_text: str,
    ) -> list[dict[str, str]]:
        conversation = [dict(message) for message in scoring_messages]
        conversation.append({"role": "assistant", "content": score_text})
        conversation.append(
            {"role": "user", "content": self.parser.REASK_PROMPT}
        )
        return conversation

    def _sampling_params(self, max_tokens: int) -> dict[str, Any]:
        return {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "max_tokens": max_tokens,
            "logprobs": False,
        }
