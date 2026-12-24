"""verl AgentLoop that appends a rubric scoring segment to a solve rollout.

The solve segment is produced by verl's single-turn agent loop. The scoring
segment is a second greedy generation on the policy rollout server; its tokens
never enter ``response_ids`` or ``response_mask``. Only the decoded scoring
text, the re-ask text, the parse status, and the timings are recorded in
``extra_fields`` for the reward side.

verl is imported lazily inside the constructor so this module stays importable
on a development machine without the training stack.
"""

from __future__ import annotations

import importlib
import uuid
from typing import Any, Mapping, Sequence

from cygnus.adapters.reward_entry import RewardEntryFactory
from cygnus.adapters.scoring_segment import (
    ScoringSegmentConfig,
    ScoringSegmentResult,
    ScoringSegmentRunner,
    TextGeneration,
)
from cygnus.reward.model import RolloutRecord
from cygnus.reward.parse import ConfidenceParser


class AgentLoopRolloutRecordFactory:
    """Builds a kernel ``RolloutRecord`` from one verl agent-loop row."""

    PROBLEM_MARKER = "PROBLEM:"

    def create(
        self,
        kwargs: Mapping[str, Any],
        solve_text: str,
    ) -> RolloutRecord:
        """Create the record from the dataset row and the decoded solve text."""
        group_id = str(
            kwargs.get("uid")
            or f"index-{kwargs.get('index', 0)}"
        )
        session_id = int(kwargs.get("session_id", 0) or 0)
        return RolloutRecord(
            rollout_id=f"{group_id}:{session_id}",
            group_id=group_id,
            question=self._question(kwargs),
            solve_segment=solve_text,
            gold_answer=self._gold_answer(kwargs),
        )

    def _question(self, kwargs: Mapping[str, Any]) -> str:
        extra_info = kwargs.get("extra_info") or {}
        if isinstance(extra_info, Mapping) and extra_info.get("question"):
            return str(extra_info["question"])
        for message in kwargs.get("raw_prompt") or ():
            if isinstance(message, Mapping) and message.get("role") == "user":
                return self._strip_problem(str(message.get("content", "")))
        return ""

    def _gold_answer(self, kwargs: Mapping[str, Any]) -> str:
        reward_model = kwargs.get("reward_model")
        if isinstance(reward_model, Mapping):
            return str(reward_model.get("ground_truth", ""))
        return "" if reward_model is None else str(reward_model)

    def _strip_problem(self, content: str) -> str:
        if self.PROBLEM_MARKER in content:
            content = content.split(self.PROBLEM_MARKER, 1)[1]
        return content.strip()


class TokenizerChatTemplate:
    """Chat-template tokenization and decoding on top of a HF tokenizer."""

    def __init__(
        self,
        tokenizer: Any,
        template_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.template_kwargs = dict(template_kwargs or {})

    def tokenize(self, messages: Sequence[Mapping[str, str]]) -> list[int]:
        result = self.tokenizer.apply_chat_template(
            [dict(message) for message in messages],
            add_generation_prompt=True,
            tokenize=True,
            **self.template_kwargs,
        )
        token_ids = self._input_ids(result)
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, str):
            raise TypeError(
                "chat template returned text instead of token ids; "
                "check the tokenizer version"
            )
        return [int(token) for token in token_ids]

    def _input_ids(self, result: Any) -> Any:
        getter = getattr(result, "get", None)
        if getter is None:
            return result
        candidate = getter("input_ids")
        return candidate if candidate is not None else result

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


class RolloutServerGenerator:
    """One token-in, token-out generation on the policy rollout server."""

    def __init__(self, server_manager: Any, tokenizer: Any) -> None:
        self.server_manager = server_manager
        self.tokenizer = tokenizer

    async def generate(
        self,
        prompt_ids: Sequence[int],
        sampling_params: Mapping[str, Any],
    ) -> TextGeneration:
        output = await self.server_manager.generate(
            request_id=uuid.uuid4().hex,
            prompt_ids=list(prompt_ids),
            sampling_params=dict(sampling_params),
        )
        token_ids = list(output.token_ids)
        extra_fields = getattr(output, "extra_fields", None) or {}
        return TextGeneration(
            text=self.tokenizer.decode(token_ids, skip_special_tokens=True),
            token_ids=tuple(token_ids),
            stop_reason=self._stop_reason(output, extra_fields),
            weight_step=self._weight_step(extra_fields),
            logprobs=self._logprobs(output, extra_fields),
        )

    @staticmethod
    def _weight_step(extra_fields: Mapping[str, Any]) -> int | None:
        """The behavior-policy step the server reports for the generation."""
        for key in ("global_steps", "min_global_steps", "max_global_steps"):
            step = extra_fields.get(key)
            if step is not None:
                return int(step)
        return None

    @staticmethod
    def _logprobs(
        output: Any, extra_fields: Mapping[str, Any]
    ) -> tuple[float, ...] | None:
        """Keep generation-side token logprobs when the server returns them."""
        raw = getattr(output, "log_probs", None)
        if raw is None:
            raw = getattr(output, "logprobs", None)
        if raw is None:
            raw = extra_fields.get("logprobs")
        if raw is None:
            return None
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        values: list[float] = []
        for item in raw:
            if isinstance(item, Mapping):
                item = item.get("logprob")
            if item is None:
                return None
            values.append(float(item))
        return tuple(values)

    @staticmethod
    def _stop_reason(output: Any, extra_fields: Mapping[str, Any]) -> Any:
        """Keep the verl finish reason through the versioned output seam."""
        reason = getattr(output, "stop_reason", None)
        if reason is not None:
            return reason
        reason = extra_fields.get("stop_reason")
        if reason is None:
            reason = extra_fields.get("finish_reason")
        return reason


class RubricAgentLoop:
    """Compose the single-turn solve loop with one rubric scoring segment."""

    def __init__(
        self,
        trainer_config: Any = None,
        server_manager: Any = None,
        tokenizer: Any = None,
        processor: Any = None,
        dataset_cls: Any = None,
        data_config: Any = None,
        scoring_max_tokens: int = 512,
        reask_max_tokens: int = 20,
        solve_loop: Any = None,
        scoring_runner: ScoringSegmentRunner | None = None,
        **kwargs: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.solve_loop = solve_loop or self._create_solve_loop(
            trainer_config,
            server_manager,
            tokenizer,
            processor,
            dataset_cls,
            data_config,
            kwargs,
        )
        self.scoring_runner = scoring_runner or self._create_scoring_runner(
            server_manager,
            tokenizer,
            data_config,
            scoring_max_tokens,
            reask_max_tokens,
        )
        self.records = AgentLoopRolloutRecordFactory()

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> Any:
        """Run the solve segment, then one scoring segment, and return solve tokens."""
        output = await self.solve_loop.run(sampling_params, **kwargs)
        solve_text = self.tokenizer.decode(
            output.response_ids, skip_special_tokens=True
        )
        record = self.records.create(kwargs, solve_text)
        output.extra_fields["solve_generate_s"] = float(
            getattr(output.metrics, "generate_sequences", 0.0)
        )
        output.extra_fields["scoring_step"] = self._step(kwargs)
        try:
            result = await self.scoring_runner.score(
                list(kwargs.get("raw_prompt") or ()), record
            )
        except Exception as error:
            output.extra_fields["scoring_error"] = (
                f"{type(error).__name__}: {error}"
            )
            output.extra_fields["scoring_parse_status"] = "error"
            return output
        output.extra_fields.update(self._scoring_fields(result))
        return output

    def _scoring_fields(
        self, result: ScoringSegmentResult
    ) -> dict[str, Any]:
        return {
            "scoring_text": result.score_text,
            "reask_text": result.reask_text,
            "scoring_parse_status": result.parse_status.value,
            "scoring_confidence": result.confidence,
            "scoring_elapsed_s": result.scoring_elapsed_s,
            "scoring_generate_s": result.scoring_generate_s,
            "reask_generate_s": result.reask_generate_s,
            "scoring_prompt_tokens": result.scoring_prompt_tokens,
            "scoring_completion_tokens": result.scoring_completion_tokens,
        }

    def _create_solve_loop(
        self,
        trainer_config: Any,
        server_manager: Any,
        tokenizer: Any,
        processor: Any,
        dataset_cls: Any,
        data_config: Any,
        extra_kwargs: Mapping[str, Any],
    ) -> Any:
        module = importlib.import_module(
            "verl.experimental.agent_loop.single_turn_agent_loop"
        )
        solve_loop_class = getattr(module, "SingleTurnAgentLoop")
        return solve_loop_class(
            trainer_config=trainer_config,
            server_manager=server_manager,
            tokenizer=tokenizer,
            processor=processor,
            dataset_cls=dataset_cls,
            data_config=data_config,
            **dict(extra_kwargs),
        )

    def _create_scoring_runner(
        self,
        server_manager: Any,
        tokenizer: Any,
        data_config: Any,
        scoring_max_tokens: int,
        reask_max_tokens: int,
    ) -> ScoringSegmentRunner:
        template_kwargs: Mapping[str, Any] = {}
        if data_config is not None:
            template_kwargs = (
                data_config.config.get("apply_chat_template_kwargs", {}) or {}
            )
        return ScoringSegmentRunner(
            template=TokenizerChatTemplate(tokenizer, template_kwargs),
            generator=RolloutServerGenerator(server_manager, tokenizer),
            parser=ConfidenceParser(),
            rubric=RewardEntryFactory().policy().rubric,
            config=ScoringSegmentConfig(
                max_tokens=int(scoring_max_tokens),
                reask_max_tokens=int(reask_max_tokens),
            ),
        )

    def _step(self, kwargs: Mapping[str, Any]) -> int | None:
        step = kwargs.get("global_steps")
        if step is None:
            return None
        return int(step)
