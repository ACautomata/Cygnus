import unittest
from cygnus.adapters.eval import PaperConfidenceReader
from cygnus.reward.model import ParseStatus
from cygnus.reward.parse import ConfidenceParser

READER = PaperConfidenceReader(ConfidenceParser())


class TestConfidence(unittest.TestCase):

    def test_confidence_in_the_response_uses_the_kernel_rule(self):
        observation = READER.read_initial(
            "<analysis>checked</analysis><confidence>75</confidence>"
        )

        assert observation.confidence == 0.75
        assert observation.status is ParseStatus.SUCCESS
        assert observation.needs_reask is False

    def test_missing_confidence_tag_requests_a_reask(self):
        observation = READER.read_initial("<think>2 + 2</think><answer>4</answer>")

        assert observation.confidence is None
        assert observation.needs_reask is True

    def test_invalid_confidence_tag_defaults_to_zero_like_the_paper(self):
        observation = READER.read_initial("<confidence>high</confidence>")

        assert observation.confidence == 0.0
        assert observation.status is ParseStatus.FAILED
        assert observation.needs_reask is False

    def test_reask_text_is_interpreted_on_the_0_to_100_scale(self):
        observation = READER.read_reask("I would say 72.")

        assert observation.confidence == 0.72
        assert observation.status is ParseStatus.REASKED_SUCCESS
        assert observation.needs_reask is False

    def test_failed_reask_defaults_to_zero_like_the_paper(self):
        observation = READER.read_reask("no number here")

        assert observation.confidence == 0.0
        assert observation.status is ParseStatus.FAILED
        assert observation.needs_reask is False
