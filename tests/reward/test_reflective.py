import hashlib
import json

import pytest

from cygnus.reward.model import RolloutRecord
from cygnus.reward.reflective import (
    ReflectiveRubric,
    ScoringGateFailure,
    ScoringTrainingGate,
)
import unittest

SYSTEM_PROMPT = "You are a careful assistant."


class ExampleRollouts:
    """Builds the rollout records used by the reflective-rubric tests."""

    def make(
        self,
        question: str = "What is 3 + 4?",
        solve_segment: str = "3 + 4 = 7, so the answer is 7.",
        gold_answer: str = "GOLD_SECRET_42",
    ) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question=question,
            solve_segment=solve_segment,
            gold_answer=gold_answer,
        )


















VALID_RESPONSE = (
    "<analysis>\n"
    "1. Uncertain reasoning: the multiplication is direct and no step is uncertain.\n"
    "2. Calculation fidelity: 17 * 23 = 391 is checked digit by digit.\n"
    "3. Independent verification: 17 * 20 + 17 * 3 = 340 + 51 = 391 agrees.\n"
    "4. Answer alignment: 391 directly answers the question.\n"
    "</analysis>\n"
    "<confidence>0.8</confidence>"
)
























THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"
THINK_PREFIX = (
    THINK_OPEN + "\nLet me reconsider the arithmetic before scoring.\n" + THINK_CLOSE + "\n"
)


class TestReflectiveRequest(unittest.TestCase):

    def test_request_is_system_context_plus_one_user_message(self):
        example_rollouts = ExampleRollouts()
        request = ReflectiveRubric().request(
            example_rollouts.make()
        )

        assert [turn.role for turn in request.turns] == ["system", "user"]
        assert request.turns[0].content == ReflectiveRubric.SYSTEM_PROMPT
        assert "<think>" not in request.turns[0].content
        assert "<answer>" not in request.turns[0].content
        assert "<analysis>" in request.turns[0].content
        assert "<confidence>" in request.turns[0].content

    def test_request_places_question_and_solve_segment_once_in_order(self):
        example_rollouts = ExampleRollouts()
        question = "What is 17 * 23?"
        solve_segment = "17 * 23 = 391. The final answer is 391."
        request = ReflectiveRubric().request(
            example_rollouts.make(question=question, solve_segment=solve_segment),
        )

        user = request.turns[1].content
        assert user.count(question) == 1
        assert user.count(solve_segment) == 1
        assert user.index(question) < user.index(solve_segment)

    def test_request_orders_task_question_solution_checks_and_protocol(self):
        example_rollouts = ExampleRollouts()
        request = ReflectiveRubric().request(
            example_rollouts.make(
                question="QUESTION_MARKER",
                solve_segment="SOLUTION_MARKER",
            ),
        )

        user = request.turns[1].content
        markers = [
            "Assess the solution",
            "QUESTION_MARKER",
            "SOLUTION_MARKER",
            "Uncertain reasoning",
            "Calculation fidelity",
            "Independent verification",
            "Answer alignment",
            "<analysis>",
            "<confidence>",
        ]
        positions = [user.index(marker) for marker in markers]
        assert positions == sorted(positions)

    def test_request_never_contains_the_gold_answer(self):
        example_rollouts = ExampleRollouts()
        request = ReflectiveRubric().request(
            example_rollouts.make(gold_answer="GOLD_SECRET_42"),
        )

        full_prompt = "\n".join(turn.content for turn in request.turns)
        assert "GOLD_SECRET_42" not in full_prompt

    def test_request_states_the_confidence_target_and_affirmative_checks(self):
        example_rollouts = ExampleRollouts()
        request = ReflectiveRubric().request(example_rollouts.make())

        user = request.turns[1].content
        assert request.confidence_target == ReflectiveRubric.CONFIDENCE_TARGET
        assert ReflectiveRubric.CONFIDENCE_TARGET in user
        assert "probability that the final answer in the solution correctly answers the original problem" in user
        assert len(ReflectiveRubric.CHECKS) == 4
        for check in ReflectiveRubric.CHECKS:
            assert check in user
        assert "Do not" not in user

    def test_request_has_a_stable_version_and_complete_request_hash(self):
        example_rollouts = ExampleRollouts()
        request = ReflectiveRubric().request(example_rollouts.make())

        assert request.version == ReflectiveRubric.VERSION == "reflective-v2"
        expected = hashlib.sha256(
            json.dumps(
                [{"role": turn.role, "content": turn.content} for turn in request.turns],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        assert request.prompt_hash == expected

    def test_request_hash_changes_with_solve_segment(self):
        example_rollouts = ExampleRollouts()
        rubric = ReflectiveRubric()
        base = rubric.request(example_rollouts.make())
        other_solve = rubric.request(
            example_rollouts.make(solve_segment="Different solution.")
        )

        assert base.prompt_hash != other_solve.prompt_hash


class TestScoringTrainingGate(unittest.TestCase):

    def test_accepted_scoring_segment_gets_the_pure_brier_term_for_correct_outcome(self):
        verdict = ScoringTrainingGate().evaluate(
            VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is True
        assert verdict.reward == pytest.approx(1.0 - (1 - 0.8) ** 2)
        assert verdict.loss_mask == 1
        assert verdict.confidence == pytest.approx(0.8)
        assert verdict.failure_reason is None
        assert verdict.truncated is False

    def test_accepted_scoring_segment_gets_the_pure_brier_term_for_incorrect_outcome(self):
        verdict = ScoringTrainingGate().evaluate(
            VALID_RESPONSE, outcome=0, truncated=False
        )

        assert verdict.accepted is True
        assert verdict.reward == pytest.approx(1.0 - (0 - 0.8) ** 2)
        assert verdict.loss_mask == 1

    def test_accepted_scoring_segment_reward_matches_brier_formula_for_low_confidence(self):
        response = VALID_RESPONSE.replace("<confidence>0.8</confidence>", "<confidence>0.2</confidence>")
        verdict = ScoringTrainingGate().evaluate(response, outcome=0, truncated=False)

        assert verdict.accepted is True
        assert verdict.reward == pytest.approx(1.0 - (0 - 0.2) ** 2)

    def test_trailing_whitespace_after_confidence_is_accepted(self):
        verdict = ScoringTrainingGate().evaluate(
            VALID_RESPONSE + "\n  \n", outcome=1, truncated=False
        )

        assert verdict.accepted is True
        assert verdict.loss_mask == 1

    def test_leading_whitespace_before_analysis_is_accepted(self):
        verdict = ScoringTrainingGate().evaluate(
            "\n  " + VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is True

    def test_invalid_scoring_segment_gets_zero_reward_and_zero_loss_mask(self):
        for response, reason in [
        (
            "1. a\n2. b\n3. c\n4. d\n<confidence>0.8</confidence>",
            ScoringGateFailure.MISSING_ANALYSIS,
        ),
        (
            "<analysis>checked</analysis><confidence>0.8</confidence>",
            ScoringGateFailure.MISSING_NUMBERED_CHECKS,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n</analysis><confidence>0.8</confidence>",
            ScoringGateFailure.MISSING_NUMBERED_CHECKS,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>",
            ScoringGateFailure.MISSING_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>0.8</confidence><confidence>0.7</confidence>",
            ScoringGateFailure.DUPLICATE_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>high</confidence>",
            ScoringGateFailure.NONNUMERIC_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>nan</confidence>",
            ScoringGateFailure.NONFINITE_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>inf</confidence>",
            ScoringGateFailure.NONFINITE_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>1.5</confidence>",
            ScoringGateFailure.OUT_OF_RANGE_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>-0.1</confidence>",
            ScoringGateFailure.OUT_OF_RANGE_CONFIDENCE,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>0.8</confidence> extra",
            ScoringGateFailure.TRAILING_CONTENT,
        ),
        (
            "extra <analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>0.8</confidence>",
            ScoringGateFailure.LEADING_CONTENT,
        ),
        (
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<analysis>1. a\n2. b\n3. c\n4. d\n</analysis>"
            "<confidence>0.8</confidence>",
            ScoringGateFailure.DUPLICATE_ANALYSIS,
        ),
    ]:
            with self.subTest(response=response, reason=reason):
                verdict = ScoringTrainingGate().evaluate(response, outcome=1, truncated=False)

                assert verdict.accepted is False
                assert verdict.reward == 0.0
                assert verdict.loss_mask == 0
                assert verdict.failure_reason is reason

    def test_truncated_scoring_segment_is_rejected_even_when_content_parses(self):
        verdict = ScoringTrainingGate().evaluate(
            VALID_RESPONSE, outcome=1, truncated=True
        )

        assert verdict.accepted is False
        assert verdict.reward == 0.0
        assert verdict.loss_mask == 0
        assert verdict.failure_reason is ScoringGateFailure.TRUNCATED
        assert verdict.truncated is True

    def test_truncation_takes_priority_over_content_failures(self):
        verdict = ScoringTrainingGate().evaluate(
            "partial output", outcome=1, truncated=True
        )

        assert verdict.failure_reason is ScoringGateFailure.TRUNCATED

    def test_parseable_confidence_is_retained_for_diagnostics_on_failure(self):
        trailing = ScoringTrainingGate().evaluate(
            VALID_RESPONSE + " extra", outcome=1, truncated=False
        )
        nonnumeric = ScoringTrainingGate().evaluate(
            VALID_RESPONSE.replace("0.8", "high"), outcome=1, truncated=False
        )

        assert trailing.confidence == pytest.approx(0.8)
        assert nonnumeric.confidence is None

    def test_duplicate_confidence_has_no_retained_confidence(self):
        response = VALID_RESPONSE + "<confidence>0.7</confidence>"
        verdict = ScoringTrainingGate().evaluate(response, outcome=1, truncated=False)

        assert verdict.confidence is None

    def test_judge_decides_protocol_acceptance_without_an_outcome(self):
        accepted = ScoringTrainingGate().judge(VALID_RESPONSE, truncated=False)
        rejected = ScoringTrainingGate().judge("partial output", truncated=True)

        assert accepted.accepted is True
        assert accepted.confidence == pytest.approx(0.8)
        assert accepted.failure_reason is None
        assert rejected.accepted is False
        assert rejected.failure_reason is ScoringGateFailure.TRUNCATED
        assert rejected.truncated is True

    def test_leading_think_block_is_stripped_and_recorded_for_audit(self):
        verdict = ScoringTrainingGate().evaluate(
            THINK_PREFIX + VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is True
        assert verdict.reward == pytest.approx(1.0 - (1 - 0.8) ** 2)
        assert verdict.loss_mask == 1
        assert verdict.confidence == pytest.approx(0.8)
        assert verdict.failure_reason is None
        assert verdict.stripped_leading_think is True

    def test_judge_records_the_stripped_leading_think_block(self):
        judgement = ScoringTrainingGate().judge(
            THINK_PREFIX + VALID_RESPONSE, truncated=False
        )

        assert judgement.accepted is True
        assert judgement.stripped_leading_think is True

    def test_confidence_inside_a_stripped_think_block_is_not_read(self):
        response = (
            THINK_OPEN
            + "\nI was briefly <confidence>0.1</confidence> sure.\n"
            + THINK_CLOSE
            + "\n"
            + VALID_RESPONSE
        )
        verdict = ScoringTrainingGate().evaluate(response, outcome=1, truncated=False)

        assert verdict.accepted is True
        assert verdict.confidence == pytest.approx(0.8)
        assert verdict.stripped_leading_think is True

    def test_think_block_followed_by_invalid_protocol_content_still_fails(self):
        verdict = ScoringTrainingGate().evaluate(
            THINK_PREFIX + "<analysis>checked</analysis><confidence>0.8</confidence>",
            outcome=1,
            truncated=False,
        )

        assert verdict.accepted is False
        assert verdict.reward == 0.0
        assert verdict.loss_mask == 0
        assert verdict.failure_reason is ScoringGateFailure.MISSING_NUMBERED_CHECKS
        assert verdict.stripped_leading_think is True

    def test_think_block_followed_by_leading_content_still_fails(self):
        verdict = ScoringTrainingGate().evaluate(
            THINK_PREFIX + "extra " + VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is False
        assert verdict.failure_reason is ScoringGateFailure.LEADING_CONTENT
        assert verdict.stripped_leading_think is True

    def test_unclosed_think_block_is_not_stripped_and_is_leading_content(self):
        verdict = ScoringTrainingGate().evaluate(
            THINK_OPEN + "\nno closing tag here\n" + VALID_RESPONSE,
            outcome=1,
            truncated=False,
        )

        assert verdict.accepted is False
        assert verdict.failure_reason is ScoringGateFailure.LEADING_CONTENT
        assert verdict.stripped_leading_think is False

    def test_non_think_leading_content_is_rejected_without_stripping(self):
        verdict = ScoringTrainingGate().evaluate(
            "extra " + VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is False
        assert verdict.failure_reason is ScoringGateFailure.LEADING_CONTENT
        assert verdict.stripped_leading_think is False

    def test_accepted_response_without_think_block_records_no_stripping(self):
        verdict = ScoringTrainingGate().evaluate(
            VALID_RESPONSE, outcome=1, truncated=False
        )

        assert verdict.accepted is True
        assert verdict.stripped_leading_think is False

    def test_output_format_asks_for_an_analysis_that_starts_with_the_analysis_tag(self):
        assert "Start the analysis directly with <analysis>" in ReflectiveRubric.OUTPUT_FORMAT
        assert "Do not" not in ReflectiveRubric.OUTPUT_FORMAT
