from cygnus.adapters.reflective_scorer import ReflectiveScorer
from cygnus.reward.model import RolloutRecord
from cygnus.reward.reflective import ReflectiveRubric
from tests.adapters.fakes import ScriptedGenerator

SYSTEM_PROMPT = "You are a careful assistant."


def make_request():
    record = RolloutRecord(
        rollout_id="r1",
        group_id="g1",
        question="What is 3 + 4?",
        solve_segment="3 + 4 = 7, so the answer is 7.",
        gold_answer="7",
    )
    return ReflectiveRubric().request(record, SYSTEM_PROMPT)


def test_scorer_sends_exactly_the_request_turns_without_assistant_history():
    generator = ScriptedGenerator(["<analysis>...</analysis><confidence>0.8</confidence>"])
    scorer = ReflectiveScorer(generator)
    request = make_request()

    text = scorer.score(request)

    assert text == "<analysis>...</analysis><confidence>0.8</confidence>"
    sent = generator.requests[0]
    assert [message.role for message in sent.messages] == ["system", "user"]
    assert sent.messages[0].content == SYSTEM_PROMPT
    assert sent.messages[1].content == request.turns[1].content
    assert sent.temperature == 0.0
    assert sent.max_tokens == 512
    assert sent.seed == 42
    assert sent.continue_final_message is False


def test_scorer_issues_one_generation_and_has_no_reask():
    generator = ScriptedGenerator(["<analysis>...</analysis><confidence>0.8</confidence>"])
    scorer = ReflectiveScorer(generator)

    scorer.score(make_request())

    assert len(generator.requests) == 1
    assert not hasattr(scorer, "reask")
