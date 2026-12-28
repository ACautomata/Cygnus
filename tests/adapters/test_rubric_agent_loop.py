import asyncio
from dataclasses import dataclass, field

import pytest

from cygnus.adapters.rubric_agent_loop import RolloutServerGenerator
from cygnus.adapters.rubric_agent_loop import (
    AgentLoopRolloutRecordFactory,
    RubricAgentLoop,
    TokenizerChatTemplate,
)
from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.adapters.scoring_segment import ScoringSegmentResult
import unittest

SOLVE_TEXT = "<think>3 + 4 = 7</think><answer>7</answer>"
RAW_PROMPT = [
    {"role": "system", "content": "system prompt"},
    {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
]


@dataclass
class Metrics:
    generate_sequences: float = 1.25


@dataclass
class FakeOutput:
    prompt_ids: list
    response_ids: list
    response_mask: list
    extra_fields: dict = field(default_factory=dict)
    metrics: Metrics = field(default_factory=Metrics)
    response_logprobs: list | None = None
    num_turns: int = 2


class FakeTokenizer:
    def __init__(self, table):
        self.table = dict(table)
        self.decoded = []

    def decode(self, token_ids, skip_special_tokens=True):
        values = list(token_ids)
        self.decoded.append(values)
        return "".join(self.table.get(int(value), "") for value in values)

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        return [len(messages), len(messages[-1]["content"])]


class FakeSolveLoop:
    def __init__(self, output):
        self.output = output
        self.requests = []

    async def run(self, sampling_params, **kwargs):
        self.requests.append((sampling_params, kwargs))
        return self.output


class FakeScoringRunner:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.requests = []

    async def score(self, messages, record):
        self.requests.append((list(messages), record))
        if self.error is not None:
            raise self.error
        return self.result


class ResultFactory:
    def make(self, status=ParseStatus.SUCCESS, confidence=0.8):
        return ScoringSegmentResult(
            score_text="<analysis>ok</analysis><confidence>0.8</confidence>",
            reask_text="",
            confidence=confidence,
            parse_status=status,
            scoring_elapsed_s=2.5,
            scoring_generate_s=2.0,
            reask_generate_s=0.0,
            scoring_prompt_tokens=120,
            scoring_completion_tokens=30,
        )


class Harness:
    def make(self, result=None, error=None):
        output = FakeOutput(
            prompt_ids=[1],
            response_ids=[2, 3, 4],
            response_mask=[1, 1, 1],
        )
        solve_loop = FakeSolveLoop(output)
        runner = FakeScoringRunner(result=result or ResultFactory().make(), error=error)
        tokenizer = FakeTokenizer({2: "<think>", 3: "3 + 4 = 7", 4: "</think>"})
        loop = RubricAgentLoop(
            solve_loop=solve_loop,
            scoring_runner=runner,
            tokenizer=tokenizer,
        )
        return loop, solve_loop, runner, output

    def kwargs(self):
        return {
            "raw_prompt": [dict(message) for message in RAW_PROMPT],
            "uid": "group-1",
            "session_id": 3,
            "global_steps": 7,
            "extra_info": {"question": "What is 3 + 4?"},
            "reward_model": {"ground_truth": "7"},
        }


class BatchEncodingDouble:
    """Double for transformers 5.x, which returns a mapping from the template."""

    def get(self, key):
        if key == "input_ids":
            return [11, 12, 13]
        return None


class TokenizerWithBatchEncoding:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        return BatchEncodingDouble()

    def decode(self, token_ids, skip_special_tokens=True):
        return "decoded"


class TensorDouble:
    """Double for tensor-like token ids."""

    def tolist(self):
        return [21, 22]


class TokenizerWithTensor:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **kwargs):
        return TensorDouble()

    def decode(self, token_ids, skip_special_tokens=True):
        return "decoded"


class FakeTokenOutput:
    def __init__(self, token_ids, extra_fields, **attributes):
        self.token_ids = token_ids
        self.extra_fields = extra_fields
        for name, value in attributes.items():
            setattr(self, name, value)


class FakeServerManager:
    def __init__(self, output):
        self.output = output
        self.requests = []

    async def generate(self, request_id, prompt_ids, sampling_params):
        self.requests.append(
            (request_id, list(prompt_ids), dict(sampling_params))
        )
        return self.output


class TestRubricAgentLoop(unittest.TestCase):
    def _fixture_harness(self):
        return Harness()

    def test_solve_tokens_are_the_only_response_tokens(self):
        harness = self._fixture_harness()
        loop, _, runner, _ = harness.make()

        output = asyncio.run(loop.run({}, **harness.kwargs()))

        assert output.response_ids == [2, 3, 4]
        assert output.response_mask == [1, 1, 1]
        assert len(runner.requests) == 1

    def test_scoring_segment_metadata_is_recorded_in_extra_fields(self):
        harness = self._fixture_harness()
        loop, _, runner, _ = harness.make()

        output = asyncio.run(loop.run({}, **harness.kwargs()))

        extra = output.extra_fields
        assert extra["scoring_text"] == (
            "<analysis>ok</analysis><confidence>0.8</confidence>"
        )
        assert extra["reask_text"] == ""
        assert extra["scoring_parse_status"] == ParseStatus.SUCCESS.value
        assert extra["scoring_confidence"] == pytest.approx(0.8)
        assert extra["scoring_elapsed_s"] == pytest.approx(2.5)
        assert extra["scoring_generate_s"] == pytest.approx(2.0)
        assert extra["reask_generate_s"] == pytest.approx(0.0)
        assert extra["solve_generate_s"] == pytest.approx(1.25)
        assert extra["scoring_step"] == 7

    def test_scoring_runner_receives_the_solve_conversation_and_an_unmodified_solve_segment(self):
        harness = self._fixture_harness()
        loop, _, runner, _ = harness.make()

        asyncio.run(loop.run({}, **harness.kwargs()))

        messages, record = runner.requests[0]
        assert messages == RAW_PROMPT
        assert record.solve_segment == "<think>3 + 4 = 7</think>"
        assert record.group_id == "group-1"
        assert record.rollout_id == "group-1:3"
        assert record.question == "What is 3 + 4?"
        assert record.gold_answer == "7"

    def test_a_scoring_generation_error_does_not_fail_the_solve_rollout(self):
        harness = self._fixture_harness()
        loop, _, _, _ = harness.make(error=RuntimeError("server rejected prompt"))

        output = asyncio.run(loop.run({}, **harness.kwargs()))

        assert output.response_ids == [2, 3, 4]
        assert "server rejected prompt" in output.extra_fields["scoring_error"]
        assert output.extra_fields["scoring_parse_status"] == "error"

    def test_record_factory_falls_back_to_the_prompt_text_for_the_question(self):
        factory = AgentLoopRolloutRecordFactory()
        kwargs = {
            "raw_prompt": [dict(message) for message in RAW_PROMPT],
            "uid": "group-9",
            "session_id": 1,
            "reward_model": {"ground_truth": "7"},
            "extra_info": {},
        }

        record = factory.create(kwargs, SOLVE_TEXT)

        assert record.question == "What is 3 + 4?"
        assert record.group_id == "group-9"
        assert record.rollout_id == "group-9:1"
        assert record.gold_answer == "7"

    def test_record_factory_uses_extra_info_and_accepts_missing_session_id(self):
        factory = AgentLoopRolloutRecordFactory()
        kwargs = {
            "raw_prompt": [],
            "uid": "group-9",
            "reward_model": {"ground_truth": "7"},
            "extra_info": {"question": "q"},
        }

        record = factory.create(kwargs, SOLVE_TEXT)

        assert record.question == "q"
        assert record.rollout_id == "group-9:0"

    def test_chat_template_reads_input_ids_from_a_batch_encoding(self):
        template = TokenizerChatTemplate(TokenizerWithBatchEncoding())

        assert template.tokenize(RAW_PROMPT) == [11, 12, 13]

    def test_chat_template_reads_tensor_input_ids(self):
        template = TokenizerChatTemplate(TokenizerWithTensor())

        assert template.tokenize(RAW_PROMPT) == [21, 22]

    def test_rollout_server_generator_records_the_policy_weight_step(self):
        manager = FakeServerManager(
            FakeTokenOutput([1, 2], {"global_steps": 11, "min_global_steps": 11})
        )
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a", 2: "b"}))

        generation = asyncio.run(generator.generate([5, 6], {"max_tokens": 8}))

        assert generation.text == "ab"
        assert generation.token_ids == (1, 2)
        assert generation.weight_step == 11

    def test_rollout_server_generator_reports_no_weight_step_without_the_field(self):
        manager = FakeServerManager(FakeTokenOutput([1], {}))
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a"}))

        generation = asyncio.run(generator.generate([5], {"max_tokens": 8}))

        assert generation.weight_step is None

    def test_rollout_server_generator_preserves_finish_reason_from_extra_fields(self):
        manager = FakeServerManager(FakeTokenOutput([1], {"finish_reason": "length"}))
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a"}))
        generation = asyncio.run(generator.generate([5], {"max_tokens": 8}))
        assert generation.stop_reason == "length"

    def test_rollout_server_generator_reads_log_probs_from_the_server_output(self):
        manager = FakeServerManager(
            FakeTokenOutput([1, 2], {}, log_probs=[-0.25, -0.75])
        )
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a", 2: "b"}))

        generation = asyncio.run(generator.generate([5, 6], {"max_tokens": 8}))

        assert generation.logprobs == (-0.25, -0.75)

    def test_rollout_server_generator_falls_back_to_extra_field_logprobs(self):
        manager = FakeServerManager(
            FakeTokenOutput([1], {"logprobs": [-0.5]})
        )
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a"}))

        generation = asyncio.run(generator.generate([5], {"max_tokens": 8}))

        assert generation.logprobs == (-0.5,)

    def test_rollout_server_generator_falls_back_to_min_global_steps(self):
        manager = FakeServerManager(
            FakeTokenOutput([1], {"min_global_steps": 12, "max_global_steps": 12})
        )
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a"}))

        generation = asyncio.run(generator.generate([5], {"max_tokens": 8}))

        assert generation.weight_step == 12

    def test_rollout_server_generator_falls_back_to_max_global_steps(self):
        manager = FakeServerManager(
            FakeTokenOutput([1], {"max_global_steps": 13})
        )
        generator = RolloutServerGenerator(manager, FakeTokenizer({1: "a"}))

        generation = asyncio.run(generator.generate([5], {"max_tokens": 8}))

        assert generation.weight_step == 13
