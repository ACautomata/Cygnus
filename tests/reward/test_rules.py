from concurrent.futures import ThreadPoolExecutor, TimeoutError

import pytest

from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    MainThreadMathVerifier,
    MathVerificationError,
    OutcomeJudge,
    RewardFormula,
)

FORMAT_RULE = FormatRule()
ANSWER_EXTRACTOR = AnswerExtractor()
OUTCOME_JUDGE = OutcomeJudge()
REWARD_FORMULA = RewardFormula()


def test_ta_format_accepts_think_then_answer():
    content = "<think>2 + 2 = 4</think>\n<answer>4</answer>"
    assert FORMAT_RULE.accepts(content, "ta") is True


def test_ta_format_rejects_text_after_answer():
    content = "<think>2 + 2 = 4</think>\n<answer>4</answer>\nextra"
    assert FORMAT_RULE.accepts(content, "ta") is False


def test_ta_format_rejects_missing_closing_think_tag():
    content = "<answer>4</answer>"
    assert FORMAT_RULE.accepts(content, "ta") is False


def test_tabc_format_requires_parseable_confidence_in_unit_interval():
    good = (
        "<think>reasoning</think>\n<answer>4</answer>\n"
        "<analysis>checks</analysis>\n<confidence>0.7</confidence>"
    )
    assert FORMAT_RULE.accepts(good, "tabc") is True

    out_of_range = good.replace("0.7", "70")
    assert FORMAT_RULE.accepts(out_of_range, "tabc") is False


def test_tabc_format_rejects_missing_analysis():
    content = "<think>x</think><answer>4</answer><confidence>0.7</confidence>"
    assert FORMAT_RULE.accepts(content, "tabc") is False


def test_answer_extraction_uses_the_last_answer_tag():
    content = "<think>x</think><answer>1</answer> then <answer> 2 </answer>"
    assert ANSWER_EXTRACTOR.last_answer(content) == " 2 "


def test_answer_extraction_returns_none_when_tag_is_missing():
    assert ANSWER_EXTRACTOR.last_answer("<think>x</think>") is None


def test_math_verify_grades_numeric_answers():
    assert OUTCOME_JUDGE.is_correct("42", "42") is True
    assert OUTCOME_JUDGE.is_correct("42", "41") is False


def test_math_verify_parses_the_model_answer_not_the_gold():
    assert OUTCOME_JUDGE.is_correct("4", "The answer is 4") is True
    assert OUTCOME_JUDGE.is_correct("4", "no number here") is False


def test_outcome_judge_works_from_an_async_worker_thread():
    with ThreadPoolExecutor(max_workers=1) as executor:
        correct = executor.submit(OUTCOME_JUDGE.is_correct, "42", "42")
        wrong = executor.submit(OUTCOME_JUDGE.is_correct, "42", "41")
        assert correct.result(timeout=30) is True
        assert wrong.result(timeout=30) is False


def test_brier_term_matches_the_definition():
    assert REWARD_FORMULA.brier_term(1, 0.8) == pytest.approx(0.96)
    assert REWARD_FORMULA.brier_term(0, 0.8) == pytest.approx(0.36)
    assert REWARD_FORMULA.brier_term(1, 1.0) == pytest.approx(1.0)
    assert REWARD_FORMULA.brier_term(0, 0.0) == pytest.approx(1.0)


def test_compose_reward_uses_three_half_weights():
    assert REWARD_FORMULA.compose(True, 1, 0.96, 0.5) == pytest.approx(1.48)
    assert REWARD_FORMULA.compose(True, 0, 0.36, 0.5) == pytest.approx(0.68)


def test_compose_reward_without_a_brier_term():
    assert REWARD_FORMULA.compose(True, 1, 0.0, 0.0) == pytest.approx(1.0)
    assert REWARD_FORMULA.compose(True, 0, 0.0, 0.0) == pytest.approx(0.5)


def test_format_failure_makes_the_reward_zero():
    assert REWARD_FORMULA.compose(False, 0, 0.0, 0.5) == 0.0


def test_reward_endpoints_from_the_research_note():
    assert REWARD_FORMULA.compose(
        True, 1, REWARD_FORMULA.brier_term(1, 1.0), 0.5
    ) == pytest.approx(1.5)
    assert REWARD_FORMULA.compose(
        True, 1, REWARD_FORMULA.brier_term(1, 0.0), 0.5
    ) == pytest.approx(1.0)
    assert REWARD_FORMULA.compose(
        True, 0, REWARD_FORMULA.brier_term(0, 0.0), 0.5
    ) == pytest.approx(1.0)
    assert REWARD_FORMULA.compose(
        True, 0, REWARD_FORMULA.brier_term(0, 1.0), 0.5
    ) == pytest.approx(0.5)


def test_math_verifier_exception_is_an_explicit_judging_failure():
    class BrokenVerifier:
        def is_correct(self, gold_answer, answer):
            raise RuntimeError("math-verify worker failed")

    judge = OutcomeJudge(BrokenVerifier())

    with pytest.raises(MathVerificationError, match="math-verify worker failed"):
        judge.is_correct("42", "42")


def test_math_verify_worker_timeout_is_an_explicit_failure():
    verifier = MainThreadMathVerifier(timeout_seconds=0.000000001)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(verifier.is_correct, "42", "42")
        with pytest.raises(MathVerificationError, match="timed out") as caught:
            future.result(timeout=30)

    assert isinstance(caught.value.__cause__, TimeoutError)


def test_math_verifier_keeps_executor_and_lock_state_per_instance():
    first = MainThreadMathVerifier()
    second = MainThreadMathVerifier()

    assert "_executor" not in vars(MainThreadMathVerifier)
    assert "_lock" not in vars(MainThreadMathVerifier)
    assert first._executor is None
    assert second._executor is None
    assert first._lock is not second._lock
