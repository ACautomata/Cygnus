from cygnus.reward.model import RolloutRecord
from cygnus.reward.rubric import Rubric
import unittest


RUBRIC = Rubric()


class ExampleRollouts:
    """Builds the rollout records used by the rubric contract tests."""

    def make(self, solve_segment: str) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 3 + 4?",
            solve_segment=solve_segment,
            gold_answer="7",
        )


class TestRubric(unittest.TestCase):
    def test_scoring_request_states_the_four_checks_in_order(self):
        example_rollouts = ExampleRollouts()
        prompt = RUBRIC.scoring_request(
            example_rollouts.make("<think>x</think>")
        ).prompt.lower()
        markers = [
            "reasoning steps",
            "computation",
            "independent check",
            "final answer",
        ]
        positions = [prompt.index(marker) for marker in markers]
        assert positions == sorted(positions)
        assert len(positions) == 4

    def test_scoring_request_carries_the_solve_segment_verbatim(self):
        example_rollouts = ExampleRollouts()
        solve_segment = "<think>\n  keep  the spacing\n</think>\n\n<answer> 7 </answer>\n"
        prompt = RUBRIC.scoring_request(example_rollouts.make(solve_segment)).prompt
        assert solve_segment in prompt

    def test_scoring_request_states_the_output_format(self):
        example_rollouts = ExampleRollouts()
        prompt = RUBRIC.scoring_request(example_rollouts.make("<think>x</think>")).prompt
        assert "<analysis>" in prompt
        assert "<confidence>" in prompt
        assert "between 0 and 1" in prompt

    def test_rubric_contains_four_checks_and_the_behavior_rules(self):
        example_rollouts = ExampleRollouts()
        assert len(Rubric.CHECKS) == 4
        prompt = RUBRIC.scoring_request(example_rollouts.make("<think>x</think>")).prompt
        assert "Do not modify or rewrite the solution" in prompt
        assert "specific uncertainties" in prompt
