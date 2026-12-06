from cygnus.adapters.judge import MathCorrectnessJudge
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge

JUDGE = MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge())


def test_math_judge_reads_the_last_answer_tag():
    response = (
        "<think>first attempt 3</think><answer>3</answer>"
        "<think>retry</think><answer>4</answer>"
    )

    assert JUDGE.is_correct("4", response) is True


def test_math_judge_uses_math_verify_on_the_extracted_answer():
    assert JUDGE.is_correct("4", "<think>2 + 2</think><answer>The answer is 4</answer>")
    assert JUDGE.is_correct("4", "<think>2 + 2</think><answer>4</answer>") is True
    assert JUDGE.is_correct("4", "<think>2 + 2</think><answer>5</answer>") is False


def test_math_judge_marks_a_missing_answer_as_incorrect():
    assert JUDGE.is_correct("4", "<think>2 + 2</think>") is False
