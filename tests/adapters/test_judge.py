import pytest

from cygnus.adapters.judge import (
    CorrectnessJudge,
    ExactMatchJudge,
    JudgeCatalog,
    JudgePrompt,
    JudgeSettings,
    JudgeStatus,
    LlmCorrectnessJudge,
    MathCorrectnessJudge,
)
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge
from tests.adapters.fakes import ScriptedGenerator
import unittest

MATH_JUDGE = MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge())












class LlmJudgeHarness:
    """Builds the Llama judge with a scripted generation boundary."""

    def judge(self, response, judge_response):
        generator = ScriptedGenerator([judge_response])
        judge = LlmCorrectnessJudge(
            generator=generator,
            prompt=JudgePrompt(),
            answer_extractor=AnswerExtractor(),
            settings=JudgeSettings(),
        )
        judgement = judge.judge(
            "What is 3 + 4?",
            "7",
            f"<think>private reasoning</think><answer>{response}</answer>",
        )
        return generator, judgement


class TestJudge(unittest.TestCase):

    def test_math_judge_reads_the_last_answer_tag(self):
        judgement = MATH_JUDGE.judge(
            "",
            "4",
            (
                "<think>first attempt 3</think><answer>3</answer>"
                "<think>retry</think><answer>4</answer>"
            ),
        )

        assert judgement.correct is True
        assert judgement.status is JudgeStatus.SUCCESS
        assert judgement.candidate_answer == "4"

    def test_math_judge_uses_math_verify_on_the_extracted_answer(self):
        assert (
            MATH_JUDGE.judge(
                "", "4", "<think>2 + 2</think><answer>The answer is 4</answer>"
            ).correct
            is True
        )
        assert (
            MATH_JUDGE.judge("", "4", "<think>2 + 2</think><answer>4</answer>").correct
            is True
        )
        assert (
            MATH_JUDGE.judge("", "4", "<think>2 + 2</think><answer>5</answer>").correct
            is False
        )

    def test_math_judge_marks_a_missing_answer_as_incorrect(self):
        judgement = MATH_JUDGE.judge("", "4", "<think>2 + 2</think>")

        assert judgement.correct is False
        assert judgement.status is JudgeStatus.SUCCESS

    def test_exact_match_judge_normalizes_case_punctuation_and_articles(self):
        judge = ExactMatchJudge(AnswerExtractor())

        assert (
            judge.judge("", "The Eiffel Tower", "<answer>eiffel tower</answer>").correct
            is True
        )
        assert (
            judge.judge("", "The Eiffel Tower", "<answer>the Louvre</answer>").correct
            is False
        )

    def test_exact_match_judge_marks_a_missing_answer_as_incorrect(self):
        judgement = ExactMatchJudge(AnswerExtractor()).judge(
            "", "4", "<think>2 + 2</think>"
        )

        assert judgement.correct is False
        assert judgement.status is JudgeStatus.SUCCESS

    def test_llm_judge_sends_only_the_final_answer_to_the_judge(self):
        llm_judge_harness = LlmJudgeHarness()
        generator, judgement = llm_judge_harness.judge("7", "YES")

        request = generator.requests[0]
        assert request.messages[0].role == "system"
        assert request.messages[0].content == JudgePrompt.SYSTEM
        user_prompt = request.messages[1].content
        assert "What is 3 + 4?" in user_prompt
        assert "Ground Truth Answers: 7" in user_prompt
        assert "Model Generated Answer: 7" in user_prompt
        assert "private reasoning" not in user_prompt
        assert request.temperature == 0.0
        assert request.max_tokens == 20
        assert judgement.correct is True
        assert judgement.status is JudgeStatus.SUCCESS
        assert judgement.candidate_answer == "7"

    def test_llm_judge_treats_no_as_incorrect(self):
        llm_judge_harness = LlmJudgeHarness()
        _, judgement = llm_judge_harness.judge("8", "NO")

        assert judgement.correct is False
        assert judgement.status is JudgeStatus.SUCCESS

    def test_llm_judge_counts_an_unparsable_verdict(self):
        llm_judge_harness = LlmJudgeHarness()
        _, judgement = llm_judge_harness.judge("7", "I am not sure.")

        assert judgement.correct is False
        assert judgement.status is JudgeStatus.FAILED

    def test_llm_judge_uses_i_dont_know_when_the_answer_tag_is_missing(self):
        llm_judge_harness = LlmJudgeHarness()
        generator = ScriptedGenerator(["YES"])
        judge = LlmCorrectnessJudge(
            generator=generator,
            prompt=JudgePrompt(),
            answer_extractor=AnswerExtractor(),
            settings=JudgeSettings(),
        )

        judgement = judge.judge("What is 3 + 4?", "7", "<think>no final tag</think>")

        assert "Model Generated Answer: I don't know" in (
            generator.requests[0].messages[1].content
        )
        assert judgement.correct is True
        assert judgement.status is JudgeStatus.SUCCESS

    def test_judge_catalog_routes_each_correctness_mode(self):
        math_judge = MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge())
        exact_judge = ExactMatchJudge(AnswerExtractor())
        llm_judge = LlmCorrectnessJudge(
            ScriptedGenerator(["YES"]),
            JudgePrompt(),
            AnswerExtractor(),
            JudgeSettings(),
        )
        catalog = JudgeCatalog(
            math_judge=math_judge,
            exact_judge=exact_judge,
            llm_judge=llm_judge,
        )

        assert catalog.judge_for("math") is math_judge
        assert catalog.judge_for("exact") is exact_judge
        assert catalog.judge_for("llm") is llm_judge

    def test_judge_catalog_rejects_an_unknown_mode(self):
        catalog = JudgeCatalog(
            math_judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
            llm_judge=LlmCorrectnessJudge(
                ScriptedGenerator(["YES"]),
                JudgePrompt(),
                AnswerExtractor(),
                JudgeSettings(),
            ),
        )

        with pytest.raises(ValueError, match="unknown correctness mode"):
            catalog.judge_for("guess")

    def test_judge_catalog_requires_a_configured_endpoint_for_llm_mode(self):
        catalog = JudgeCatalog(
            math_judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
        )

        assert catalog.judge_for("math") is not None
        with pytest.raises(ValueError, match="judge endpoint"):
            catalog.judge_for("llm")

    def test_math_judge_falls_back_to_normalized_exact_match(self):
        judgement = MATH_JUDGE.judge("", "p - q", "<answer>p - q</answer>")

        assert judgement.correct is True
        assert judgement.candidate_answer == "p - q"

    def test_math_judge_normalizes_case_punctuation_and_articles(self):
        judgement = MATH_JUDGE.judge("", "The Answer, 7.", "<answer>answer 7</answer>")

        assert judgement.correct is True

    def test_math_judge_still_rejects_a_different_normalized_answer(self):
        judgement = MATH_JUDGE.judge("", "The Answer, 7.", "<answer>answer 8</answer>")

        assert judgement.correct is False

    def test_exact_match_judge_matches_training_normalization_policy(self):
        judge = ExactMatchJudge(AnswerExtractor())

        assert judge.judge("", "The Eiffel Tower", "<answer></answer>").correct is False
        assert judge.judge("", "the", "<answer>the</answer>").correct is False
        assert judge.judge("", "Paris", "<answer>Paris, France</answer>").correct is False
        assert (
            judge.judge("", "Paris", "<think>reason</think><answer>paris!</answer>").correct
            is True
        )
