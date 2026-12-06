import pytest

from cygnus.reward.rules import format_ok


def test_ta_format_accepts_think_then_answer():
    content = "<think>2 + 2 = 4</think>\n<answer>4</answer>"
    assert format_ok(content, "ta") is True


def test_ta_format_rejects_text_after_answer():
    content = "<think>2 + 2 = 4</think>\n<answer>4</answer>\nextra"
    assert format_ok(content, "ta") is False


def test_ta_format_rejects_missing_closing_think_tag():
    content = "<answer>4</answer>"
    assert format_ok(content, "ta") is False


def test_tabc_format_requires_parseable_confidence_in_unit_interval():
    good = (
        "<think>reasoning</think>\n<answer>4</answer>\n"
        "<analysis>checks</analysis>\n<confidence>0.7</confidence>"
    )
    assert format_ok(good, "tabc") is True

    out_of_range = good.replace("0.7", "70")
    assert format_ok(out_of_range, "tabc") is False


def test_tabc_format_rejects_missing_analysis():
    content = "<think>x</think><answer>4</answer><confidence>0.7</confidence>"
    assert format_ok(content, "tabc") is False


from cygnus.reward.rules import (
    brier_term,
    compose_reward,
    extract_last_answer,
    is_correct,
)


def test_answer_extraction_uses_the_last_answer_tag():
    content = "<think>x</think><answer>1</answer> then <answer> 2 </answer>"
    assert extract_last_answer(content) == " 2 "


def test_answer_extraction_returns_none_when_tag_is_missing():
    assert extract_last_answer("<think>x</think>") is None


def test_math_verify_grades_numeric_answers():
    assert is_correct("42", "42") is True
    assert is_correct("42", "41") is False


def test_math_verify_parses_the_model_answer_not_the_gold():
    assert is_correct("4", "The answer is 4") is True
    assert is_correct("4", "no number here") is False


def test_brier_term_matches_the_definition():
    assert brier_term(1, 0.8) == pytest.approx(0.96)
    assert brier_term(0, 0.8) == pytest.approx(0.36)
    assert brier_term(1, 1.0) == pytest.approx(1.0)
    assert brier_term(0, 0.0) == pytest.approx(1.0)


def test_compose_reward_uses_three_half_weights():
    assert compose_reward(True, 1, 0.96, 0.5) == pytest.approx(1.48)
    assert compose_reward(True, 0, 0.36, 0.5) == pytest.approx(0.68)


def test_compose_reward_without_a_brier_term():
    assert compose_reward(True, 1, 0.0, 0.0) == pytest.approx(1.0)
    assert compose_reward(True, 0, 0.0, 0.0) == pytest.approx(0.5)


def test_format_failure_makes_the_reward_zero():
    assert compose_reward(False, 0, 0.0, 0.5) == 0.0


def test_reward_endpoints_from_the_research_note():
    assert compose_reward(True, 1, brier_term(1, 1.0), 0.5) == pytest.approx(1.5)
    assert compose_reward(True, 1, brier_term(1, 0.0), 0.5) == pytest.approx(1.0)
    assert compose_reward(True, 0, brier_term(0, 0.0), 0.5) == pytest.approx(1.0)
    assert compose_reward(True, 0, brier_term(0, 1.0), 0.5) == pytest.approx(0.5)
