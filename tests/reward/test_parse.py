import pytest
from cygnus.reward.parse import ConfidenceParser
import unittest


PARSER = ConfidenceParser()


class TestConfidenceParse(unittest.TestCase):
    def test_confidence_uses_the_last_tag(self):
        text = "<confidence>0.2</confidence> then <confidence>0.7</confidence>"
        assert PARSER.parse(text) == pytest.approx(0.7)

    def test_confidence_between_one_and_hundred_is_divided_by_hundred(self):
        assert PARSER.parse("<confidence>75</confidence>") == pytest.approx(0.75)
        assert PARSER.parse("<confidence>100</confidence>") == pytest.approx(1.0)

    def test_unit_interval_confidence_is_kept(self):
        assert PARSER.parse("<confidence>0</confidence>") == pytest.approx(0.0)
        assert PARSER.parse("<confidence>1</confidence>") == pytest.approx(1.0)
        assert PARSER.parse("<confidence>0.25</confidence>") == pytest.approx(0.25)

    def test_confidence_number_inside_extra_text_is_extracted(self):
        assert PARSER.parse("<confidence>I am 80 percent sure</confidence>") == pytest.approx(0.8)

    def test_confidence_parse_failures(self):
        assert PARSER.parse("no tag") is None
        assert PARSER.parse("<confidence>high</confidence>") is None
        assert PARSER.parse("<confidence>150</confidence>") is None
        assert PARSER.parse("<confidence>-3</confidence>") is None

    def test_reask_prompt_is_the_exact_paper_sentence(self):
        assert ConfidenceParser.REASK_PROMPT == (
            "Thinking time ended \n\n. My verbalized confidence in my answer "
            "as a number between 0 and 100 is equal to "
        )

    def test_reask_result_is_interpreted_on_a_0_to_100_scale(self):
        assert PARSER.parse_reask("80") == pytest.approx(0.8)
        assert PARSER.parse_reask("0") == pytest.approx(0.0)
        assert PARSER.parse_reask("100") == pytest.approx(1.0)

    def test_reask_result_finds_a_number_in_text(self):
        assert PARSER.parse_reask("I would say 72.") == pytest.approx(0.72)

    def test_reask_result_uses_the_last_confidence_tag_when_present(self):
        assert PARSER.parse_reask("<confidence>60</confidence>") == pytest.approx(0.6)

    def test_reask_parse_failures(self):
        assert PARSER.parse_reask("no number") is None
        assert PARSER.parse_reask("150") is None

    def test_reask_accepts_explicit_tags_and_confidence_short_answers(self):
        assert PARSER.parse_reask("80") == pytest.approx(0.8)
        assert PARSER.parse_reask("0") == pytest.approx(0.0)
        assert PARSER.parse_reask("100") == pytest.approx(1.0)
        assert PARSER.parse_reask("80.") == pytest.approx(0.8)
        assert PARSER.parse_reask("  80  ") == pytest.approx(0.8)
        assert PARSER.parse_reask("80%") == pytest.approx(0.8)
        assert PARSER.parse_reask("<confidence>60</confidence>") == pytest.approx(0.6)
        assert PARSER.parse_reask("My confidence is 80") == pytest.approx(0.8)
        assert PARSER.parse_reask("I would say 72.") == pytest.approx(0.72)

    def test_reask_rejects_analysis_think_and_numbered_list_restarts(self):
        assert PARSER.parse_reask(
            "<analysis>\n1. **Uncertain Reasoning Steps**: The solution... 3 + 4"
        ) is None
        assert PARSER.parse_reask(
            "<analysis>Checking 50 percent and 3 steps"
        ) is None
        assert PARSER.parse_reask(
            "<think>Let me reconsider 80 percent of the 2 cases</think>"
        ) is None
        assert PARSER.parse_reask("1. **Calculation**: 3 + 4 = 7") is None
        assert PARSER.parse_reask("1. First check 80") is None
        assert PARSER.parse_reask(
            "thinking through step 2, there are 4 reasons and 75 percent"
        ) is None

    def test_reask_rejects_truncated_partial_tags_and_reasoning_prose(self):
        assert PARSER.parse_reask("</analysis>\n<confidence") is None
        assert PARSER.parse_reask("</analysis>\n<confidence 75") is None
        assert PARSER.parse_reask("<confidence") is None
        assert PARSER.parse_reask("The answer is 80 because of 3 checks") is None
        assert PARSER.parse_reask("I think there are 80 problems in 2 sets") is None

    def test_reask_rejects_out_of_range_and_invalid_numbers_everywhere(self):
        for text in (
            "150",
            "-3",
            "-0.5",
            "150.",
            "My confidence is 150",
            "I would say 150.",
            "<confidence>150</confidence>",
            "<confidence>-3</confidence>",
            "nan",
            "inf",
            "-inf",
            "",
            "eighty",
        ):
            assert PARSER.parse_reask(text) is None, text

    def test_first_pass_parse_and_impute_contract_unchanged(self):
        assert PARSER.parse("<analysis>3 + 4 = 7</analysis><confidence>80</confidence>") == pytest.approx(0.8)
        assert PARSER.parse("<analysis>80</analysis>") is None
        assert PARSER.impute([0.2, None, 0.8]) == pytest.approx([0.2, 0.5, 0.8])
        assert PARSER.impute([None, None]) == pytest.approx([0.5, 0.5])

    def test_impute_missing_uses_the_group_mean(self):
        assert PARSER.impute([0.4, None, 0.8]) == pytest.approx([0.4, 0.6, 0.8])

    def test_impute_missing_uses_half_when_the_group_has_no_valid_values(self):
        assert PARSER.impute([None, None]) == pytest.approx([0.5, 0.5])

    def test_impute_missing_keeps_valid_values(self):
        assert PARSER.impute([0.2, 0.4]) == pytest.approx([0.2, 0.4])
