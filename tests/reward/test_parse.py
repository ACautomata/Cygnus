import pytest

from cygnus.reward.parse import (
    REASK_PROMPT,
    impute_missing,
    parse_confidence,
    parse_reask_confidence,
)


def test_confidence_uses_the_last_tag():
    text = "<confidence>0.2</confidence> then <confidence>0.7</confidence>"
    assert parse_confidence(text) == pytest.approx(0.7)


def test_confidence_between_one_and_hundred_is_divided_by_hundred():
    assert parse_confidence("<confidence>75</confidence>") == pytest.approx(0.75)
    assert parse_confidence("<confidence>100</confidence>") == pytest.approx(1.0)


def test_unit_interval_confidence_is_kept():
    assert parse_confidence("<confidence>0</confidence>") == pytest.approx(0.0)
    assert parse_confidence("<confidence>1</confidence>") == pytest.approx(1.0)
    assert parse_confidence("<confidence>0.25</confidence>") == pytest.approx(0.25)


def test_confidence_number_inside_extra_text_is_extracted():
    assert parse_confidence("<confidence>I am 80 percent sure</confidence>") == pytest.approx(0.8)


def test_confidence_parse_failures():
    assert parse_confidence("no tag") is None
    assert parse_confidence("<confidence>high</confidence>") is None
    assert parse_confidence("<confidence>150</confidence>") is None
    assert parse_confidence("<confidence>-3</confidence>") is None


def test_reask_prompt_is_the_exact_paper_sentence():
    assert REASK_PROMPT == (
        "Thinking time ended \n\n. My verbalized confidence in my answer "
        "as a number between 0 and 100 is equal to "
    )


def test_reask_result_is_interpreted_on_a_0_to_100_scale():
    assert parse_reask_confidence("80") == pytest.approx(0.8)
    assert parse_reask_confidence("0") == pytest.approx(0.0)
    assert parse_reask_confidence("100") == pytest.approx(1.0)


def test_reask_result_finds_a_number_in_text():
    assert parse_reask_confidence("I would say 72.") == pytest.approx(0.72)


def test_reask_result_uses_the_last_confidence_tag_when_present():
    assert parse_reask_confidence("<confidence>60</confidence>") == pytest.approx(0.6)


def test_reask_parse_failures():
    assert parse_reask_confidence("no number") is None
    assert parse_reask_confidence("150") is None


def test_impute_missing_uses_the_group_mean():
    assert impute_missing([0.4, None, 0.8]) == pytest.approx([0.4, 0.6, 0.8])


def test_impute_missing_uses_half_when_the_group_has_no_valid_values():
    assert impute_missing([None, None]) == pytest.approx([0.5, 0.5])


def test_impute_missing_keeps_valid_values():
    assert impute_missing([0.2, 0.4]) == pytest.approx([0.2, 0.4])
