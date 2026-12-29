"""The synchronous dual-segment rollout of the rubric-rlcr-st arm."""

import asyncio
from dataclasses import dataclass, field

import pytest

from cygnus.adapters.prompts import GEN_PROMPT
from cygnus.adapters.scoring_segment import TextGeneration
from cygnus.adapters.scoring_training_loop import ScoringTrainingAgentLoop
from cygnus.reward.model import RolloutRecord
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.reward.scoring_arm import (
    ScoringTrainingConfig,
    SegmentTrajectory,
    SegmentType,
)
import unittest

SYSTEM_PROMPT = "You are a careful assistant."
SOLVE_TEXT = "3 + 4 = 7, so the answer is 7."
RAW_PROMPT = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
]
GOLD_ANSWER = "GOLD-ANSWER-NOT-IN-PROMPT"

PRODUCTION_PATH = "cygnus/adapters/scoring_training_loop.py"

@dataclass
class Metrics:
    generate_sequences: float = 1.25


@dataclass
class FakeSolveOutput:
    prompt_ids: list
    response_ids: list
    response_mask: list
    response_logprobs: list | None = None
    extra_fields: dict = field(default_factory=dict)
    metrics: Metrics = field(default_factory=Metrics)


class FakeTokenizer:
    def __init__(self, table):
        self.table = dict(table)
        self.template_requests = []

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(self.table.get(int(token), "") for token in token_ids)

    def apply_chat_template(
        self, messages, add_generation_prompt, tokenize, **kwargs
    ):
        self.template_requests.append(
            [dict(message) for message in messages]
        )
        return [len(messages), len(messages[-1]["content"])]


class FakeSolveLoop:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    async def run(self, sampling_params, **kwargs):
        self.requests.append((sampling_params, kwargs))
        if not self.outputs:
            raise AssertionError("FakeSolveLoop ran out of outputs")
        return self.outputs.pop(0)


class FakeScoringGenerator:
    def __init__(self, generations):
        self.generations = list(generations)
        self.requests = []

    async def generate(self, prompt_ids, sampling_params):
        self.requests.append((list(prompt_ids), dict(sampling_params)))
        if not self.generations:
            raise AssertionError("FakeScoringGenerator ran out of generations")
        return self.generations.pop(0)


class Harness:
    def make(self, generations=None, solve_outputs=None, config=None):
        tokenizer = FakeTokenizer({2: "3 + 4 = 7", 3: ", so ", 4: "the answer is 7."})
        solve_loop = FakeSolveLoop(
            solve_outputs if solve_outputs is not None else [ScoringTrainingLoopFixture().make_solve_output()]
        )
        generator = FakeScoringGenerator(
            generations if generations is not None else [ScoringTrainingLoopFixture().make_generation()]
        )
        loop = ScoringTrainingAgentLoop(
            solve_loop=solve_loop,
            scoring_generator=generator,
            tokenizer=tokenizer,
            config=config or ScoringTrainingConfig(),
        )
        return loop, solve_loop, generator, tokenizer


class FailingGenerator:
    """Scoring generator double that fails the scoring generation."""

    async def generate(self, prompt_ids, sampling_params):
        raise RuntimeError("server unavailable")


class ScoringTrainingLoopFixture:
    """Deterministic construction for this module's external-contract tests."""

    def make_solve_output(self):
        return FakeSolveOutput(
            prompt_ids=[1, 2],
            response_ids=[2, 3, 4],
            response_mask=[1, 1, 1],
            response_logprobs=[-0.1, -0.2, -0.3],
            extra_fields={"global_steps": 7},
        )

    def make_generation(self, **overrides):
        values = {
            "text": "<analysis>1. ok</analysis><confidence>0.8</confidence>",
            "token_ids": (20, 21),
            "stop_reason": "completed",
            "weight_step": 7,
            "logprobs": (-0.4, -0.5),
        }
        values.update(overrides)
        return TextGeneration(**values)

    def make_kwargs(self, session_id=0):
        return {
            "raw_prompt": [dict(message) for message in RAW_PROMPT],
            "uid": "group-1",
            "session_id": session_id,
            "global_steps": 7,
            "extra_info": {"question": "What is 3 + 4?"},
            "reward_model": {"ground_truth": GOLD_ANSWER},
        }

    def run_rollouts(self, loop, count=1):
        return [
            asyncio.run(loop.run({}, **ScoringTrainingLoopFixture().make_kwargs(session_id)))
            for session_id in range(count)
        ]


class TestScoringTrainingLoop(unittest.TestCase):
    def test_each_rollout_produces_one_solve_and_one_matching_scoring_trajectory(self):
        loop, _, generator, tokenizer = Harness().make(
            generations=[ScoringTrainingLoopFixture().make_generation() for _ in range(3)],
            solve_outputs=[ScoringTrainingLoopFixture().make_solve_output() for _ in range(3)],
        )

        outputs = ScoringTrainingLoopFixture().run_rollouts(loop, count=3)

        solves = [
            SegmentTrajectory.from_dict(output.extra_fields["solve_trajectory"])
            for output in outputs
        ]
        scorings = [
            SegmentTrajectory.from_dict(output.extra_fields["scoring_trajectory"])
            for output in outputs
        ]
        assert len(solves) == 3
        assert len(scorings) == 3
        assert all(item.segment_type is SegmentType.SOLVE for item in solves)
        assert all(item.segment_type is SegmentType.SCORING for item in scorings)
        assert all(item.question_group == "group-1" for item in solves + scorings)
        assert [item.source_rollout_id for item in solves] == [
            "group-1:0",
            "group-1:1",
            "group-1:2",
        ]
        assert [item.source_rollout_id for item in scorings] == [
            item.source_rollout_id for item in solves
        ]
        assert [item.training_uid for item in solves] == [
            "group-1:solve",
            "group-1:solve",
            "group-1:solve",
        ]
        assert [item.training_uid for item in scorings] == [
            "group-1:scoring",
            "group-1:scoring",
            "group-1:scoring",
        ]
        assert [item.prompt_ids for item in scorings] == [
            tuple(prompt_ids) for prompt_ids, _ in generator.requests
        ]
        assert len(tokenizer.template_requests) == 3

    def test_both_trajectories_retain_tokens_mask_logprobs_and_weight_step(self):
        loop, _, _, _ = Harness().make()

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        solve = SegmentTrajectory.from_dict(output.extra_fields["solve_trajectory"])
        scoring = SegmentTrajectory.from_dict(
            output.extra_fields["scoring_trajectory"]
        )
        assert solve.prompt_ids == (1, 2)
        assert solve.response_ids == (2, 3, 4)
        assert solve.response_mask == (1, 1, 1)
        assert solve.old_logprobs == (-0.1, -0.2, -0.3)
        assert solve.weight_step == 7
        assert scoring.prompt_ids == (2, len(ReflectiveRubric().request(
            RolloutRecord(
                rollout_id="group-1:0",
                group_id="group-1",
                question="What is 3 + 4?",
                solve_segment=SOLVE_TEXT,
                gold_answer=GOLD_ANSWER,
            ),
        ).turns[1].content))
        assert scoring.response_ids == (20, 21)
        assert scoring.response_mask == (1, 1)
        assert scoring.old_logprobs == (-0.4, -0.5)
        assert scoring.weight_step == 7
        assert scoring.prompt_hash

    def test_scoring_request_is_the_reflective_request_verbatim_without_gold(self):
        loop, _, generator, tokenizer = Harness().make()

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        record = RolloutRecord(
            rollout_id="group-1:0",
            group_id="group-1",
            question="What is 3 + 4?",
            solve_segment=SOLVE_TEXT,
            gold_answer=GOLD_ANSWER,
        )
        request = ReflectiveRubric().request(record)
        sent = tokenizer.template_requests[0]
        assert sent == [
            {"role": turn.role, "content": turn.content} for turn in request.turns
        ]
        assert [message["role"] for message in sent] == ["system", "user"]
        assert sent[0]["content"] == ReflectiveRubric.SYSTEM_PROMPT
        assert GOLD_ANSWER not in sent[1]["content"]
        assert output.extra_fields["scoring_prompt_hash"] == request.prompt_hash
        assert output.extra_fields["rubric_version"] == ReflectiveRubric.VERSION
        assert output.extra_fields["scoring_arm"] == "rubric-rlcr-st"

    def test_scoring_request_ignores_the_solve_protocol_system_prompt(self):
        loop, _, _, tokenizer = Harness().make()
        raw_prompt = [{"role": "system", "content": GEN_PROMPT}, *RAW_PROMPT[1:]]
        asyncio.run(loop.run({}, raw_prompt=raw_prompt))

        sent = tokenizer.template_requests[0]
        assert sent[0]["content"] == ReflectiveRubric.SYSTEM_PROMPT
        assert sent[0]["content"] != GEN_PROMPT
        assert "<think>" not in sent[0]["content"]

    def test_scoring_generation_samples_at_temperature_0_7_and_top_p_1_0(self):
        loop, _, generator, _ = Harness().make()

        ScoringTrainingLoopFixture().run_rollouts(loop)

        _, sampling_params = generator.requests[0]
        assert sampling_params["temperature"] == 0.7
        assert sampling_params["top_p"] == 1.0
        assert sampling_params["top_k"] == -1
        assert sampling_params["max_tokens"] == 2048
        assert sampling_params["temperature"] != 0.0

    def test_truncated_scoring_segment_gets_a_zero_response_mask(self):
        loop, _, _, _ = Harness().make(
            generations=[ScoringTrainingLoopFixture().make_generation(stop_reason="length")]
        )

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        scoring = SegmentTrajectory.from_dict(
            output.extra_fields["scoring_trajectory"]
        )
        assert scoring.truncated is True
        assert scoring.response_mask == (0, 0)
        assert scoring.effective_tokens == 0

    def test_solve_generation_requests_logprobs_without_mutating_caller_params(self):
        loop, solve_loop, _, _ = Harness().make()
        caller_params = {"temperature": 1.0, "max_tokens": 16}

        asyncio.run(loop.run(caller_params, **ScoringTrainingLoopFixture().make_kwargs()))

        sent_params, _ = solve_loop.requests[0]
        assert sent_params["logprobs"] is True
        assert sent_params["temperature"] == 1.0
        assert sent_params["max_tokens"] == 16
        assert "logprobs" not in caller_params

    def test_solve_output_without_logprobs_is_an_explicit_error(self):
        solve_output = ScoringTrainingLoopFixture().make_solve_output()
        solve_output.response_logprobs = None
        loop, _, _, _ = Harness().make(solve_outputs=[solve_output])

        with pytest.raises(ValueError, match="old logprobs"):
            ScoringTrainingLoopFixture().run_rollouts(loop)

    def test_mismatched_weight_step_records_a_missing_scoring_pair(self):
        loop, _, _, _ = Harness().make(
            generations=[ScoringTrainingLoopFixture().make_generation(weight_step=8)]
        )

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        assert "scoring_trajectory" not in output.extra_fields
        assert output.extra_fields["scoring_failure"] == "weight_step_mismatch"
        assert "behavior policy" in output.extra_fields["scoring_error"]
        solve = SegmentTrajectory.from_dict(
            output.extra_fields["solve_trajectory"]
        )
        assert solve.segment_type is SegmentType.SOLVE
        assert solve.response_ids == (2, 3, 4)
        assert solve.weight_step == 7

    def test_missing_scoring_weight_step_records_a_missing_scoring_pair(self):
        loop, _, _, _ = Harness().make(
            generations=[ScoringTrainingLoopFixture().make_generation(weight_step=None)]
        )

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        assert "scoring_trajectory" not in output.extra_fields
        assert output.extra_fields["scoring_failure"] == "weight_step_missing"
        assert "weight step" in output.extra_fields["scoring_error"]
        assert "solve_trajectory" in output.extra_fields

    def test_missing_solve_weight_step_records_a_missing_scoring_pair(self):
        solve_output = ScoringTrainingLoopFixture().make_solve_output()
        solve_output.extra_fields = {}
        kwargs = ScoringTrainingLoopFixture().make_kwargs()
        kwargs.pop("global_steps")
        loop, _, _, _ = Harness().make(solve_outputs=[solve_output])

        output = asyncio.run(loop.run({}, **kwargs))

        assert "scoring_trajectory" not in output.extra_fields
        assert output.extra_fields["scoring_failure"] == "weight_step_missing"
        assert "solve_trajectory" in output.extra_fields

    def test_scoring_generation_failure_keeps_the_solve_trajectory_and_a_missing_marker(self):
        tokenizer = FakeTokenizer({2: "3 + 4 = 7", 3: ", so ", 4: "the answer is 7."})
        loop = ScoringTrainingAgentLoop(
            solve_loop=FakeSolveLoop([ScoringTrainingLoopFixture().make_solve_output()]),
            scoring_generator=FailingGenerator(),
            tokenizer=tokenizer,
            config=ScoringTrainingConfig(),
        )

        output = ScoringTrainingLoopFixture().run_rollouts(loop)[0]

        assert "scoring_error" in output.extra_fields
        assert output.extra_fields["scoring_failure"] == "generation_error"
        assert "scoring_trajectory" not in output.extra_fields
        solve = SegmentTrajectory.from_dict(
            output.extra_fields["solve_trajectory"]
        )
        assert solve.segment_type is SegmentType.SOLVE
        assert solve.question_group == "group-1"
        assert solve.source_rollout_id == "group-1:0"
        assert solve.response_ids == (2, 3, 4)
        assert solve.old_logprobs == (-0.1, -0.2, -0.3)
        assert output.extra_fields["rubric_version"] == ReflectiveRubric.VERSION
        assert output.extra_fields["scoring_arm"] == "rubric-rlcr-st"

    def test_construction_rejects_bimodal_and_deferred_scoring_environment(self):
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
        with pytest.raises(ValueError, match="bimodal"):
            ScoringTrainingAgentLoop(
                solve_loop=FakeSolveLoop([]),
                scoring_generator=FakeScoringGenerator([]),
                tokenizer=FakeTokenizer({}),
            )
        monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "paper")
        monkeypatch.setenv("CYGNUS_DEFERRED_SCORING", "1")
        with pytest.raises(ValueError, match="synchronous"):
            ScoringTrainingAgentLoop(
                solve_loop=FakeSolveLoop([]),
                scoring_generator=FakeScoringGenerator([]),
                tokenizer=FakeTokenizer({}),
            )
