import unittest
import pytest

from cygnus.adapters.eval import (
    GenerationSettings,
    RubricScoringStrategy,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.scorer import OpenAICompatibleScorer
from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.scorer import ReaskRequest
from tests.adapters.fakes import ScriptedGenerator

PROMPT = PaperPromptCatalog().eval_prompt("gen")
RUBRIC = Rubric()
SETTINGS = GenerationSettings()
PARSER = ConfidenceParser()


class RecordingScorer:
    """Scorer double that records requests and replays two responses."""

    def __init__(self, score_text, reask_text=""):
        self.score_text = score_text
        self.reask_text = reask_text
        self.score_requests = []
        self.reask_requests = []

    def score(self, request):
        self.score_requests.append(request)
        return self.score_text

    def reask(self, request):
        self.reask_requests.append(request)
        return self.reask_text


class RubricFixtures:
    """Builds the rollout record and the kernel scoring request."""

    def record(self):
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment="<think>3 + 4 = 7</think><answer>7</answer>",
            gold_answer="7",
        )

    def strategy(self, scorer):
        return RubricScoringStrategy(
            scorer=scorer,
            confidence_parser=PARSER,
            rubric=RUBRIC,
        )


class TestRubricScoring(unittest.TestCase):

    def test_scorer_appends_the_kernel_rubric_turn_to_the_solve_conversation(self):
        fixtures = RubricFixtures()
        generator = ScriptedGenerator(["<analysis>checked</analysis><confidence>0.8</confidence>"])
        scorer = OpenAICompatibleScorer(generator, PROMPT)
        record = fixtures.record()
        request = RUBRIC.scoring_request(record)

        text = scorer.score(request)

        assert text == "<analysis>checked</analysis><confidence>0.8</confidence>"
        sent = generator.requests[0]
        assert [message.role for message in sent.messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert sent.messages[0].content == PROMPT.system_prompt
        assert sent.messages[1].content == "\n\nPROBLEM: What is 3 + 4?\n\n"
        assert sent.messages[2].content == record.solve_segment
        assert sent.messages[3].content == request.turns[0].content
        assert sent.temperature == 0.0
        assert sent.max_tokens == 512
        assert sent.continue_final_message is False

    def test_scorer_reask_starts_a_fresh_assistant_turn(self):
        fixtures = RubricFixtures()
        generator = ScriptedGenerator(["70"])
        scorer = OpenAICompatibleScorer(generator, PROMPT)
        record = fixtures.record()

        text = scorer.reask(
            ReaskRequest(
                record=record,
                previous_response="<analysis>no tag</analysis>",
                prompt=ConfidenceParser.REASK_PROMPT,
            )
        )

        assert text == "70"
        sent = generator.requests[0]
        assert sent.messages[-2].role == "assistant"
        assert sent.messages[-2].content == "<analysis>no tag</analysis>"
        assert sent.messages[-1].content == ConfidenceParser.REASK_PROMPT
        assert sent.continue_final_message is False
        assert sent.temperature == 0.0
        assert sent.max_tokens == 20

    def test_strategy_uses_the_kernel_parser_on_the_scoring_segment(self):
        fixtures = RubricFixtures()
        scorer = RecordingScorer(
            "<analysis>checked</analysis><confidence>0.8</confidence>"
        )
        strategy = fixtures.strategy(scorer)

        readout = strategy.resolve(
            generator=ScriptedGenerator([]),
            prompt=PROMPT,
            record=fixtures.record(),
            settings=SETTINGS,
        )

        assert readout.confidence == pytest.approx(0.8)
        assert readout.status is ParseStatus.SUCCESS
        assert readout.reask_response is None
        assert len(scorer.score_requests) == 1
        assert scorer.score_requests[0].record.rollout_id == "r1"
        assert len(scorer.reask_requests) == 0

    def test_strategy_reasks_once_when_the_scoring_segment_has_no_confidence(self):
        fixtures = RubricFixtures()
        scorer = RecordingScorer(
            "<analysis>no confidence tag</analysis>", "72"
        )
        strategy = fixtures.strategy(scorer)

        readout = strategy.resolve(
            generator=ScriptedGenerator([]),
            prompt=PROMPT,
            record=fixtures.record(),
            settings=SETTINGS,
        )

        assert readout.confidence == pytest.approx(0.72)
        assert readout.status is ParseStatus.REASKED_SUCCESS
        assert readout.reask_response == "72"
        assert len(scorer.reask_requests) == 1
        assert scorer.reask_requests[0].prompt == ConfidenceParser.REASK_PROMPT
        assert (
            scorer.reask_requests[0].previous_response
            == "<analysis>no confidence tag</analysis>"
        )

    def test_reask_analysis_restart_and_partial_tag_record_parse_failure(self):
        fixtures = RubricFixtures()
        for reask_text in (
            "<analysis>\n1. **Uncertain Reasoning Steps**: The solution...",
            "1. **Calculation**: 3 + 4 = 7",
            "</analysis>\n<confidence 75",
        ):
            with self.subTest(reask_text=reask_text):
                scorer = RecordingScorer(
                    "<analysis>truncated before confidence</analysis>", reask_text
                )
                strategy = fixtures.strategy(scorer)

                readout = strategy.resolve(
                    generator=ScriptedGenerator([]),
                    prompt=PROMPT,
                    record=fixtures.record(),
                    settings=GenerationSettings(rubric_max_tokens=2048),
                )

                assert readout.confidence is None
                assert readout.status is ParseStatus.FAILED
                assert readout.reask_response == reask_text
                assert len(scorer.reask_requests) == 1
                assert len(scorer.score_requests) == 1

    def test_strategy_marks_both_failures_as_failed_without_a_third_ask(self):
        fixtures = RubricFixtures()
        scorer = RecordingScorer("<analysis>no tag</analysis>", "still no number")
        strategy = fixtures.strategy(scorer)

        readout = strategy.resolve(
            generator=ScriptedGenerator([]),
            prompt=PROMPT,
            record=fixtures.record(),
            settings=SETTINGS,
        )

        assert readout.confidence is None
        assert readout.status is ParseStatus.FAILED
        assert readout.reask_response == "still no number"
        assert len(scorer.score_requests) == 1
        assert len(scorer.reask_requests) == 1
