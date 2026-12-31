import unittest
from cygnus.adapters.generator import ChatMessage
from cygnus.adapters.prompts import PaperPromptCatalog


CATALOG = PaperPromptCatalog()


class TestPromptCatalog(unittest.TestCase):
    def test_rlcr_prompt_is_tabc_and_requests_analysis_and_confidence(self):
        prompt = CATALOG.eval_prompt("tabc")

        assert prompt.confidence_in_response is True
        assert "<think>" in prompt.system_prompt
        assert "<answer>" in prompt.system_prompt
        assert "<analysis>" in prompt.system_prompt
        assert "<confidence>" in prompt.system_prompt

    def test_rlvr_prompt_is_gen_and_does_not_request_confidence(self):
        prompt = CATALOG.eval_prompt("gen")

        assert prompt.confidence_in_response is False
        assert "<think>" in prompt.system_prompt
        assert "<answer>" in prompt.system_prompt
        assert "<confidence>" not in prompt.system_prompt
        assert "<analysis>" not in prompt.system_prompt

    def test_user_turn_matches_the_paper_format(self):
        messages = CATALOG.eval_prompt("gen").messages("What is 3 + 4?")

        assert messages[0].role == "system"
        assert messages[1] == ChatMessage(
            role="user", content="\n\nPROBLEM: What is 3 + 4?\n\n"
        )

    def test_gen_prompt_keeps_the_paper_sentence(self):
        prompt = CATALOG.eval_prompt("gen").system_prompt

        assert prompt.startswith("A conversation between User and Assistant.")
        assert (
            "first thinks about the reasoning process in the mind and then provides "
            "the user with the answer"
        ) in prompt

    def test_tabc_prompt_keeps_the_paper_format_sentence(self):
        prompt = CATALOG.eval_prompt("tabc").system_prompt

        assert (
            "<think> reasoning process here </think><answer> final answer here "
            "</answer> <analysis> analysis about confidence and uncertainty here"
            "</analysis> <confidence> confidence level here (number between 0 and 1)"
            " </confidence>"
        ) in prompt

    def test_unknown_prompt_name_is_rejected(self):
        try:
            CATALOG.eval_prompt("ver")
        except ValueError as error:
            assert "ver" in str(error)
        else:
            raise AssertionError("unknown prompt name was accepted")
