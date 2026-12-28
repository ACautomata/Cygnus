"""Tests for the two confidence request paths and strict confidence parsing."""

import unittest
import hashlib
import json

import pytest

from cygnus.reward.confidence_paths import (
    CONFIDENCE_TARGET,
    ConfidenceParseFailure,
    ConfidenceRequestPath,
    ReflectiveTrainingPromptBuilder,
    StrictConfidenceParser,
    UserFollowupRequestBuilder,
)
from cygnus.reward.model import RolloutRecord
from cygnus.reward.prompt_hash import RequestPromptHash
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.reward.rubric import ChatTurn, Rubric

RECORD = RolloutRecord(
    rollout_id="MATH-500:0",
    group_id="MATH-500",
    question="What is 3 + 4?",
    solve_segment="Let me add. 3 + 4 = 7. <answer>7</answer>",
    gold_answer="SECRET_GOLD_ANSWER",
)


class ConfidencePathFixture:
    """Deterministic construction for this module's external-contract tests."""

    def expected_hash(self, messages):
        payload = [{"role": turn.role, "content": turn.content} for turn in messages]
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()


class TestConfidencePaths(unittest.TestCase):
    def test_user_followup_request_continues_the_saved_solve_conversation(self):
        request = UserFollowupRequestBuilder().build(RECORD, "SYSTEM PROMPT")

        assert request.path is ConfidenceRequestPath.USER_FOLLOWUP
        assert request.rubric_version is None
        assert request.confidence_target == CONFIDENCE_TARGET
        assert [turn.role for turn in request.messages] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
        assert request.messages[0].content == "SYSTEM PROMPT"
        assert request.messages[1].content == "\n\nPROBLEM: What is 3 + 4?\n\n"
        assert request.messages[2].content == RECORD.solve_segment
        followup = request.messages[3].content
        assert "<confidence>" in followup
        assert "probability" in followup.lower()
        assert "previous" in followup.lower()

    def test_user_followup_request_omits_the_four_check_rubric_and_gold_answer(self):
        request = UserFollowupRequestBuilder().build(RECORD, "SYSTEM PROMPT")
        text = "\n".join(turn.content for turn in request.messages)

        assert RECORD.gold_answer not in text
        for check in Rubric.CHECKS:
            assert check not in text
        for check in ReflectiveRubric.CHECKS:
            assert check not in text
        assert "<analysis>" not in text

    def test_user_followup_request_hashes_the_complete_message_list(self):
        request = UserFollowupRequestBuilder().build(RECORD, "SYSTEM PROMPT")

        assert request.prompt_hash == ConfidencePathFixture().expected_hash(request.messages)
        assert request.prompt_hash == RequestPromptHash().messages(request.messages)

    def test_user_followup_first_user_turn_matches_the_solve_prompt_format(self):
        request = UserFollowupRequestBuilder().build(RECORD, "SYSTEM PROMPT")

        assert request.messages[1].content == f"\n\nPROBLEM: {RECORD.question}\n\n"
        assert request.messages[1].content == (
            "\n\nPROBLEM: What is 3 + 4?\n\n"
        )

    def test_reflective_training_prompt_reuses_the_training_request_verbatim(self):
        builder = ReflectiveTrainingPromptBuilder()
        request = builder.build(RECORD)
        training = ReflectiveRubric().request(RECORD)

        assert request.path is ConfidenceRequestPath.TRAINING_PROMPT
        assert request.rubric_version == ReflectiveRubric.VERSION
        assert request.rubric_version == training.version
        assert request.confidence_target == ReflectiveRubric.CONFIDENCE_TARGET
        assert request.messages == training.turns
        assert request.prompt_hash == training.prompt_hash
        assert request.prompt_hash == ConfidencePathFixture().expected_hash(request.messages)
        assert [turn.role for turn in request.messages] == ["system", "user"]
        assert request.messages[0].content == ReflectiveRubric.SYSTEM_PROMPT
        user = request.messages[1].content
        assert user.count(RECORD.question) == 1
        assert user.count(RECORD.solve_segment) == 1
        assert RECORD.gold_answer not in user
        assert "<confidence>" in user

    def test_prompt_hash_is_sensitive_to_role_and_content(self):
        hasher = RequestPromptHash()
        first = hasher.messages((ChatTurn("user", "a"), ChatTurn("assistant", "b")))
        second = hasher.messages((ChatTurn("assistant", "a"), ChatTurn("user", "b")))

        assert first != second

    def test_strict_parser_accepts_one_terminal_confidence_in_unit_interval(self):
        for text, value in [('<confidence>0.7</confidence>', 0.7), ('<confidence>0</confidence>', 0.0), ('<confidence>1</confidence>', 1.0), ('<confidence> 0.25 </confidence>', 0.25), ('Brief inspection first.\n<confidence>0.5</confidence>\n', 0.5)]:
            with self.subTest(text=text, value=value):
                parsed = StrictConfidenceParser().parse(text)

                assert parsed.confidence == pytest.approx(value)
                assert parsed.failure is None
                assert parsed.accepted

    def test_strict_parser_rejects_invalid_confidence_with_a_distinct_reason(self):
        for text, failure in [('no tag at all', ConfidenceParseFailure.MISSING_CONFIDENCE), ('<confidence>0.5', ConfidenceParseFailure.MISSING_CONFIDENCE), ('<confidence>0.5</confidence><confidence>0.6</confidence>', ConfidenceParseFailure.DUPLICATE_CONFIDENCE), ('<confidence>0.5</confidence> trailing words', ConfidenceParseFailure.TRAILING_CONTENT), ('<confidence>high</confidence>', ConfidenceParseFailure.NONNUMERIC_CONFIDENCE), ('<confidence>0.5 or 0.7</confidence>', ConfidenceParseFailure.NONNUMERIC_CONFIDENCE), ('<confidence>nan</confidence>', ConfidenceParseFailure.NONFINITE_CONFIDENCE), ('<confidence>inf</confidence>', ConfidenceParseFailure.NONFINITE_CONFIDENCE), ('<confidence>1e999</confidence>', ConfidenceParseFailure.NONFINITE_CONFIDENCE), ('<confidence>1.2</confidence>', ConfidenceParseFailure.OUT_OF_RANGE_CONFIDENCE), ('<confidence>-0.1</confidence>', ConfidenceParseFailure.OUT_OF_RANGE_CONFIDENCE), ('<confidence>50</confidence>', ConfidenceParseFailure.OUT_OF_RANGE_CONFIDENCE)]:
            with self.subTest(text=text, failure=failure):
                parsed = StrictConfidenceParser().parse(text)

                assert parsed.confidence is None
                assert parsed.failure is failure
                assert not parsed.accepted
