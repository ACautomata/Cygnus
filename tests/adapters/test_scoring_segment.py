import unittest
import pytest

from cygnus.adapters.scoring_segment import (
    ScoringSegmentConfig,
    ScoringSegmentRunner,
    TextGeneration,
)
from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric

import asyncio


SOLVE = "<think>3 + 4 = 7</think><answer>7</answer>"
MESSAGES = (
    {"role": "system", "content": "system prompt"},
    {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
)


class TokenizerDouble:
    """Chat-template double that records messages and emits stable ids."""

    def __init__(self):
        self.requests = []

    def tokenize(self, messages):
        self.requests.append(list(messages))
        return [len(messages), len(messages[-1]["content"])]

    def decode(self, token_ids):
        return ""


class GeneratorDouble:
    """Scripted text generator that records every generation request."""

    def __init__(self, responses, weight_steps=None, stop_reasons=None):
        self.responses = list(responses)
        self.weight_steps = (
            list(weight_steps)
            if weight_steps is not None
            else [None] * len(self.responses)
        )
        self.stop_reasons = (
            list(stop_reasons)
            if stop_reasons is not None
            else ["completed"] * len(self.responses)
        )
        self.requests = []

    async def generate(self, prompt_ids, sampling_params):
        self.requests.append((list(prompt_ids), dict(sampling_params)))
        if not self.responses:
            raise AssertionError("GeneratorDouble ran out of responses")
        return TextGeneration(
            text=self.responses.pop(0),
            token_ids=[1, 2, 3],
            stop_reason=self.stop_reasons.pop(0),
            weight_step=self.weight_steps.pop(0),
        )


class Clock:
    """Monotonic clock double with fixed steps."""

    def __init__(self, step=0.25):
        self.value = 0.0
        self.step = step

    def __call__(self):
        self.value += self.step
        return self.value


class RunnerHarness:
    """Builds the scoring runner with fakes at the generation seam."""

    def make(self, responses, config=None, clock=None, stop_reasons=None):
        tokenizer = TokenizerDouble()
        generator = GeneratorDouble(responses, stop_reasons=stop_reasons)
        runner = ScoringSegmentRunner(
            template=tokenizer,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=Rubric(),
            config=config or ScoringSegmentConfig(),
            clock=clock or Clock(),
        )
        return runner, tokenizer, generator

    def record(self, solve_segment=SOLVE):
        return RolloutRecord(
            rollout_id="g1:0",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment=solve_segment,
            gold_answer="7",
        )


class TestScoringSegment(unittest.TestCase):
    def test_scoring_request_contains_the_four_checks_in_order_and_the_verbatim_solution(self):
        harness = RunnerHarness()
        runner, tokenizer, _ = harness.make(
            ["<analysis>ok</analysis><confidence>0.8</confidence>"]
        )


        asyncio.run(runner.score(MESSAGES, harness.record()))

        messages = tokenizer.requests[0]
        assert messages[0] == MESSAGES[0]
        assert messages[1] == MESSAGES[1]
        assert messages[2] == {"role": "assistant", "content": SOLVE}
        scoring_prompt = messages[3]["content"]
        markers = ["reasoning steps", "computation", "independent check", "final answer"]
        positions = [scoring_prompt.lower().index(marker) for marker in markers]
        assert positions == sorted(positions)
        assert SOLVE in scoring_prompt
        assert "<confidence>" in scoring_prompt

    def test_first_scoring_generation_is_greedy_single_sample_with_the_configured_limit(self):
        harness = RunnerHarness()
        runner, _, generator = harness.make(
            ["<analysis>ok</analysis><confidence>0.8</confidence>"]
        )


        asyncio.run(runner.score(MESSAGES, harness.record()))

        assert len(generator.requests) == 1
        _, params = generator.requests[0]
        assert params["temperature"] == 0.0
        assert params["top_p"] == 1.0
        assert params["top_k"] == -1
        assert params["max_tokens"] == 512

    def test_parsed_confidence_is_reported_without_a_reask(self):
        harness = RunnerHarness()
        runner, _, generator = harness.make(
            ["<analysis>ok</analysis><confidence>0.8</confidence>"]
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.confidence == pytest.approx(0.8)
        assert result.parse_status is ParseStatus.SUCCESS
        assert result.score_text == "<analysis>ok</analysis><confidence>0.8</confidence>"
        assert result.reask_text == ""
        assert len(generator.requests) == 1

    def test_initial_numeric_confidence_is_kept_when_reask_replaces_it(self):
        harness = RunnerHarness()
        runner, _, _ = harness.make(
            ["<confidence>200</confidence>", "60"]
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.confidence_initial is None
        assert result.confidence == pytest.approx(0.6)
        assert result.parse_status is ParseStatus.REASKED_SUCCESS

    def test_parse_failure_reasks_exactly_once_with_the_paper_sentence(self):
        harness = RunnerHarness()
        runner, tokenizer, generator = harness.make(
            [
                "<analysis>no number</analysis>",
                "80",
            ]
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert len(generator.requests) == 2
        _, first_params = generator.requests[0]
        _, reask_params = generator.requests[1]
        assert first_params["max_tokens"] == 512
        assert reask_params["max_tokens"] == 20
        assert reask_params["temperature"] == 0.0

        reask_messages = tokenizer.requests[1]
        assert reask_messages[-2] == {
            "role": "assistant",
            "content": "<analysis>no number</analysis>",
        }
        assert reask_messages[-1] == {
            "role": "user",
            "content": ConfidenceParser.REASK_PROMPT,
        }
        assert result.parse_status is ParseStatus.REASKED_SUCCESS
        assert result.confidence == pytest.approx(0.8)
        assert result.reask_text == "80"

    def test_a_failed_reask_is_recorded_and_not_retried(self):
        harness = RunnerHarness()
        runner, _, generator = harness.make(
            ["<analysis>no number</analysis>", "still no number"]
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert len(generator.requests) == 2
        assert result.parse_status is ParseStatus.FAILED
        assert result.confidence is None
        assert result.reask_text == "still no number"

    def test_512_truncated_score_and_analysis_restart_reask_fail_and_keep_text(self):
        score_text = "<analysis>\n1. Uncertain steps: 3 + 4 = 7, still checking"
        reask_text = "<analysis>\n1. **Uncertain Reasoning Steps**: The solution..."
        harness = RunnerHarness()
        runner, _, generator = harness.make(
            [score_text, reask_text],
            config=ScoringSegmentConfig(max_tokens=512, reask_max_tokens=20),
            stop_reasons=["length", "length"],
        )

        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert len(generator.requests) == 2
        assert generator.requests[0][1]["max_tokens"] == 512
        assert generator.requests[1][1]["max_tokens"] == 20
        assert result.parse_status is ParseStatus.FAILED
        assert result.confidence is None
        assert result.confidence_initial is None
        assert result.score_text == score_text
        assert result.reask_text == reask_text
        assert result.scoring_finish_reason == "length"

    def test_truncated_score_and_tagged_reask_succeeds_once_at_20_tokens(self):
        score_text = "<analysis>\n1. Uncertain steps without a confidence tag"
        harness = RunnerHarness()
        runner, _, generator = harness.make(
            [score_text, "<confidence>65</confidence>"],
            config=ScoringSegmentConfig(max_tokens=512, reask_max_tokens=20),
            stop_reasons=["length", "completed"],
        )

        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert len(generator.requests) == 2
        assert generator.requests[1][1]["max_tokens"] == 20
        assert result.parse_status is ParseStatus.REASKED_SUCCESS
        assert result.confidence == pytest.approx(0.65)
        assert result.confidence_initial is None
        assert result.score_text == score_text
        assert result.reask_text == "<confidence>65</confidence>"

    def test_generation_time_is_measured_on_the_injected_clock(self):
        harness = RunnerHarness()
        runner, _, _ = harness.make(
            ["<analysis>ok</analysis><confidence>0.8</confidence>"],
            clock=Clock(step=0.5),
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.scoring_elapsed_s == pytest.approx(1.5)
        assert result.scoring_generate_s == pytest.approx(0.5)
        assert result.reask_generate_s == pytest.approx(0.0)

    def test_reask_generation_time_is_measured(self):
        harness = RunnerHarness()
        runner, _, _ = harness.make(
            ["bad", "bad"], clock=Clock(step=1.0)
        )


        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.scoring_elapsed_s == pytest.approx(5.0)
        assert result.scoring_generate_s == pytest.approx(2.0)
        assert result.reask_generate_s == pytest.approx(1.0)

    def test_scoring_configuration_is_a_value_object(self):
        config = ScoringSegmentConfig()

        assert config.max_tokens == 512
        assert config.reask_max_tokens == 20
        assert config.temperature == 0.0
        assert config.top_p == 1.0
        assert config.top_k == -1

    def test_scoring_result_reports_the_rollout_server_weight_step(self):
        harness = RunnerHarness()
        tokenizer = TokenizerDouble()
        generator = GeneratorDouble(
            ["<analysis>ok</analysis><confidence>0.8</confidence>"],
            weight_steps=[7],
        )
        runner = ScoringSegmentRunner(
            template=tokenizer,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=Rubric(),
            config=ScoringSegmentConfig(),
            clock=Clock(),
        )

        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.weight_step == 7
        assert result.reask_weight_step is None

    def test_reask_reports_both_scoring_weight_steps(self):
        harness = RunnerHarness()
        tokenizer = TokenizerDouble()
        generator = GeneratorDouble(
            ["no number here", "My confidence is 80"],
            weight_steps=[7, 8],
        )
        runner = ScoringSegmentRunner(
            template=tokenizer,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=Rubric(),
            config=ScoringSegmentConfig(),
            clock=Clock(),
        )

        result = asyncio.run(runner.score(MESSAGES, harness.record()))

        assert result.parse_status is ParseStatus.REASKED_SUCCESS
        assert result.weight_step == 7
        assert result.reask_weight_step == 8
