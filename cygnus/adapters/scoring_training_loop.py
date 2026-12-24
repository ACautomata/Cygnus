"""Synchronous dual-segment rollout for the rubric-rlcr-st arm.

One rollout produces one solve segment and one scoring segment from the same
behavior-policy step. The scoring request is the versioned reflective request
(``ReflectiveRubric.request``) sent verbatim as the system context plus one
user message; the scoring generation samples at temperature 0.7 and top_p 1.0
and never re-asks.

Both segments are returned as ``SegmentTrajectory`` value objects in
``extra_fields`` (``solve_trajectory`` and ``scoring_trajectory``): each keeps
its prompt tokens, response tokens, response mask, old logprobs, weight step,
segment type, question group, and source rollout identity. The reward and
training-row expansion stages consume those fields; this module only produces
the trajectories.

verl is imported lazily inside the constructor so this module stays importable
on a development machine without the training stack.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Mapping, Sequence

from cygnus.adapters.rubric_agent_loop import (
    AgentLoopRolloutRecordFactory,
    RolloutServerGenerator,
    TokenizerChatTemplate,
)
from cygnus.adapters.scoring_segment import TextGeneration
from cygnus.reward.reflective import ReflectiveRubric, ReflectiveScoringRequest
from cygnus.reward.scoring_arm import (
    DualSegmentSample,
    ScoringTrainingConfig,
    SegmentTrajectory,
    SegmentType,
)


class DualSegmentTrajectoryFactory:
    """Builds the solve and scoring trajectories of one rollout."""

    def __init__(
        self, records: AgentLoopRolloutRecordFactory | None = None
    ) -> None:
        self.records = records or AgentLoopRolloutRecordFactory()

    def solve(
        self, *, kwargs: Mapping[str, Any], solve_output: Any
    ) -> SegmentTrajectory:
        """Build the solve trajectory of one rollout."""
        record = self.records.create(kwargs, "")
        return SegmentTrajectory(
            segment_type=SegmentType.SOLVE,
            question_group=record.group_id,
            source_rollout_id=record.rollout_id,
            prompt_ids=tuple(solve_output.prompt_ids),
            response_ids=tuple(solve_output.response_ids),
            response_mask=tuple(solve_output.response_mask),
            old_logprobs=self._solve_logprobs(solve_output),
            weight_step=self._solve_weight_step(kwargs, solve_output),
            truncated=self._solve_truncated(solve_output),
        )

    def scoring(
        self,
        *,
        solve: SegmentTrajectory,
        scoring_prompt_ids: Sequence[int],
        scoring_generation: TextGeneration,
        prompt_hash: str,
    ) -> SegmentTrajectory:
        """Build the scoring trajectory paired with one solve trajectory."""
        scoring_truncated = scoring_generation.stop_reason == "length"
        response_ids = tuple(scoring_generation.token_ids)
        response_mask = (
            tuple(0 for _ in response_ids)
            if scoring_truncated
            else tuple(1 for _ in response_ids)
        )
        return SegmentTrajectory(
            segment_type=SegmentType.SCORING,
            question_group=solve.question_group,
            source_rollout_id=solve.source_rollout_id,
            prompt_ids=tuple(scoring_prompt_ids),
            response_ids=response_ids,
            response_mask=response_mask,
            old_logprobs=scoring_generation.logprobs,
            weight_step=scoring_generation.weight_step,
            prompt_hash=prompt_hash,
            truncated=scoring_truncated,
        )

    def create(
        self,
        *,
        kwargs: Mapping[str, Any],
        solve_output: Any,
        scoring_prompt_ids: Sequence[int],
        scoring_generation: TextGeneration,
        prompt_hash: str,
    ) -> DualSegmentSample:
        solve = self.solve(kwargs=kwargs, solve_output=solve_output)
        scoring = self.scoring(
            solve=solve,
            scoring_prompt_ids=scoring_prompt_ids,
            scoring_generation=scoring_generation,
            prompt_hash=prompt_hash,
        )
        return DualSegmentSample(solve=solve, scoring=scoring)

    @staticmethod
    def _solve_logprobs(solve_output: Any) -> tuple[float, ...]:
        raw = getattr(solve_output, "response_logprobs", None)
        if raw is None:
            raise ValueError(
                "solve segment has no behavior-policy old logprobs; the solve "
                "generation must request logprobs=True so both segments carry "
                "their own old logprobs for the ratio"
            )
        return tuple(float(value) for value in raw)

    @staticmethod
    def _solve_weight_step(
        kwargs: Mapping[str, Any], solve_output: Any
    ) -> int | None:
        extra_fields = getattr(solve_output, "extra_fields", None) or {}
        step = extra_fields.get("global_steps")
        if step is None:
            step = kwargs.get("global_steps")
        return int(step) if step is not None else None

    @staticmethod
    def _solve_truncated(solve_output: Any) -> bool:
        extra_fields = getattr(solve_output, "extra_fields", None) or {}
        if extra_fields.get("truncated"):
            return True
        return getattr(solve_output, "stop_reason", None) == "length"


class ScoringTrainingAgentLoop:
    """Run the single-turn solve loop and one sampled reflective scoring turn."""

    def __init__(
        self,
        trainer_config: Any = None,
        server_manager: Any = None,
        tokenizer: Any = None,
        processor: Any = None,
        dataset_cls: Any = None,
        data_config: Any = None,
        scoring_max_tokens: int = 512,
        solve_loop: Any = None,
        scoring_generator: Any = None,
        config: ScoringTrainingConfig | None = None,
        rubric: ReflectiveRubric | None = None,
        trajectories: DualSegmentTrajectoryFactory | None = None,
        **kwargs: Any,
    ) -> None:
        self.config = config or ScoringTrainingConfig.from_environment(os.environ)
        self.tokenizer = tokenizer
        self.scoring_max_tokens = int(scoring_max_tokens)
        self.rubric = rubric or ReflectiveRubric()
        self.records = AgentLoopRolloutRecordFactory()
        self.trajectories = trajectories or DualSegmentTrajectoryFactory(
            self.records
        )
        template_kwargs: Mapping[str, Any] = {}
        if data_config is not None:
            template_kwargs = (
                data_config.config.get("apply_chat_template_kwargs", {}) or {}
            )
        self.template = TokenizerChatTemplate(tokenizer, template_kwargs)
        self.solve_loop = solve_loop or self._create_solve_loop(
            trainer_config,
            server_manager,
            tokenizer,
            processor,
            dataset_cls,
            data_config,
            kwargs,
        )
        self.scoring_generator = scoring_generator or RolloutServerGenerator(
            server_manager, tokenizer
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> Any:
        """Run the solve segment and its one sampled scoring segment."""
        solve_sampling_params = dict(sampling_params)
        solve_sampling_params["logprobs"] = True
        output = await self.solve_loop.run(solve_sampling_params, **kwargs)
        extra_fields = getattr(output, "extra_fields", None)
        if extra_fields is None:
            extra_fields = {}
            output.extra_fields = extra_fields
        solve_text = self.tokenizer.decode(
            output.response_ids, skip_special_tokens=True
        )
        record = self.records.create(kwargs, solve_text)
        solve = self.trajectories.solve(kwargs=kwargs, solve_output=output)
        request = self.rubric.request(record, self._system_prompt(kwargs))
        scoring_prompt_ids = self.template.tokenize(
            [
                {"role": turn.role, "content": turn.content}
                for turn in request.turns
            ]
        )
        try:
            generation = await self.scoring_generator.generate(
                scoring_prompt_ids,
                self.config.scoring_sampling_params(self.scoring_max_tokens),
            )
        except Exception as error:
            extra_fields.update(
                self._failure_fields(
                    solve,
                    request,
                    f"{type(error).__name__}: {error}",
                    "generation_error",
                )
            )
            return output
        weight_step_failure = self._weight_step_failure(solve, generation)
        if weight_step_failure is not None:
            reason, message = weight_step_failure
            extra_fields.update(
                self._failure_fields(solve, request, message, reason)
            )
            return output
        scoring = self.trajectories.scoring(
            solve=solve,
            scoring_prompt_ids=scoring_prompt_ids,
            scoring_generation=generation,
            prompt_hash=request.prompt_hash,
        )
        sample = DualSegmentSample(solve=solve, scoring=scoring)
        extra_fields.update(self._fields(sample, request, generation))
        return output

    def _failure_fields(
        self,
        solve: SegmentTrajectory,
        request: ReflectiveScoringRequest,
        error: str,
        failure: str,
    ) -> dict[str, Any]:
        """Keep the solve trajectory and mark the scoring pair as missing."""
        return {
            "scoring_arm": self.config.arm_name,
            "rubric_version": request.version,
            "scoring_prompt_hash": request.prompt_hash,
            "scoring_loss_weight": self.config.scoring_loss_weight,
            "solve_trajectory": solve.to_dict(),
            "scoring_error": error,
            "scoring_failure": failure,
        }

    def _weight_step_failure(
        self,
        solve: SegmentTrajectory,
        generation: TextGeneration,
    ) -> tuple[str, str] | None:
        """Reject a scoring pair that lacks one shared behavior-policy step."""
        if solve.weight_step is None or generation.weight_step is None:
            return (
                "weight_step_missing",
                "solve and scoring segments must both record the behavior "
                "policy weight step: "
                f"{solve.weight_step!r} and {generation.weight_step!r}",
            )
        if solve.weight_step != generation.weight_step:
            return (
                "weight_step_mismatch",
                "solve and scoring segments must come from the same behavior "
                f"policy step: {solve.weight_step!r} != "
                f"{generation.weight_step!r}",
            )
        return None

    def _fields(
        self,
        sample: DualSegmentSample,
        request: ReflectiveScoringRequest,
        generation: TextGeneration,
    ) -> dict[str, Any]:
        return {
            "scoring_arm": self.config.arm_name,
            "rubric_version": request.version,
            "scoring_prompt_hash": request.prompt_hash,
            "scoring_text": generation.text,
            "scoring_stop_reason": (
                None
                if generation.stop_reason is None
                else str(generation.stop_reason)
            ),
            "scoring_weight_step": generation.weight_step,
            "scoring_loss_weight": self.config.scoring_loss_weight,
            "solve_trajectory": sample.solve.to_dict(),
            "scoring_trajectory": sample.scoring.to_dict(),
        }

    @staticmethod
    def _system_prompt(kwargs: Mapping[str, Any]) -> str:
        for message in kwargs.get("raw_prompt") or ():
            if (
                isinstance(message, Mapping)
                and message.get("role") == "system"
            ):
                return str(message.get("content", ""))
        return ""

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
