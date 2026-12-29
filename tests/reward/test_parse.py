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

    def test_impute_missing_uses_the_group_mean(self):
        assert PARSER.impute([0.4, None, 0.8]) == pytest.approx([0.4, 0.6, 0.8])

    def test_impute_missing_uses_half_when_the_group_has_no_valid_values(self):
        assert PARSER.impute([None, None]) == pytest.approx([0.5, 0.5])

    def test_impute_missing_keeps_valid_values(self):
        assert PARSER.impute([0.2, 0.4]) == pytest.approx([0.2, 0.4])
