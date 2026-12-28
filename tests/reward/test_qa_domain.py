"""QA domain policy: fixed QA rubric and normalized exact match."""


import pytest
from cygnus.adapters.reward_entry import RewardEntryFactory
from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RewardConfig,
    RewardDomain,
    RolloutRecord,
)
from cygnus.reward.policy import DomainPolicy, DomainPolicyCatalog
from cygnus.reward.rubric import QaRubric, Rubric
from cygnus.reward.rules import NormalizedExactMatchJudge
from tests.reward.fakes import FakeScorer, ForbiddenMathVerify
import unittest


TRACED_DOMAIN_POLICY = "cygnus/reward/policy.py"


class QaRollouts:
    """Builds HotPotQA rollout records for the QA domain tests."""

    def make(
        self,
        solve_segment: str = "<think>2 + 2</think><answer>2 + 2</answer>",
        gold_answer: str = "4",
    ) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment=solve_segment,
            gold_answer=gold_answer,
        )


ROLLOUTS = QaRollouts()


class QaRubricCases:
    """Fixtures for the QA rubric contract."""

    SOLVE = (
        "<think>2 + 2 = 4, so the answer should be 4.</think>\n"
        "  <answer>2 + 2</answer>"
    )

    def record(self) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment=self.SOLVE,
            gold_answer="4",
        )

    def prompt(self) -> str:
        policy = DomainPolicyCatalog().for_domain(RewardDomain.QA)
        return policy.rubric.scoring_request(self.record()).prompt


CASES = QaRubricCases()


class QaEntryCases:
    """Score QA solve segments through the kernel reward entry."""

    def score(self, solve_segment: str, gold_answer: str, confidence: str = "0.8"):
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment=solve_segment,
            gold_answer=gold_answer,
        )
        scorer = FakeScorer(
            scores={
                "r1": f"<analysis>checking</analysis><confidence>{confidence}</confidence>"
            }
        )
        entry = RewardEntry.create(
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT, domain="qa"),
        )
        return entry.score_batch([record]).entries[0]


QA_ENTRY = QaEntryCases()


class TestQaDomain(unittest.TestCase):
    def _monkeypatch(self):
        mp = pytest.MonkeyPatch()
        self.addCleanup(mp.undo)
        return mp

    def test_reward_config_accepts_the_qa_domain_and_still_defaults_to_math(self):
        assert RewardConfig(ConfidenceSource.SCORING_SEGMENT).domain is RewardDomain.MATH
        assert (
            RewardConfig(ConfidenceSource.SCORING_SEGMENT, domain="qa").domain
            is RewardDomain.QA
        )

    def test_catalog_builds_the_qa_rubric_and_normalized_exact_match(self):
        policy = DomainPolicyCatalog().for_domain(RewardDomain.QA)

        assert isinstance(policy, DomainPolicy)
        assert isinstance(policy.rubric, QaRubric)
        assert isinstance(policy.outcome_judge, NormalizedExactMatchJudge)

    def test_qa_rubric_checks_qa_failures_in_order_without_math_checks(self):
        prompt = CASES.prompt()
        text = DomainPolicyCatalog().for_domain(RewardDomain.QA).rubric.text()

        lines = [
            line
            for line in text.splitlines()
            if line[:3] in {"1. ", "2. ", "3. ", "4. "}
        ]
        assert len(lines) == 4
        assert "not sure" in lines[0].lower()
        assert "entail" in lines[1].lower()
        assert "evidence" in lines[1].lower()
        assert "paragraph" in lines[1].lower()
        assert "entity" in lines[1].lower()
        assert "contradict" in lines[1].lower()
        assert "independent check" in lines[2].lower()
        assert "final answer" in lines[3].lower()
        assert "question" in lines[3].lower()

        lowered = prompt.lower()
        for forbidden in ("arithmetic", "sign", "unit", "transcription"):
            assert forbidden not in lowered

    def test_qa_rubric_keeps_the_self_reflection_and_output_protocol(self):
        prompt = CASES.prompt()

        assert "Do not modify or rewrite the solution" in prompt
        assert "Do not repeat or continue it either" in prompt
        assert prompt.index("<analysis>") < prompt.index("<confidence>")
        assert "four checks above in order" in prompt
        assert "between 0 and 1" in prompt
        assert "confidence" in prompt.lower()

    def test_qa_scoring_request_embeds_the_verbatim_solve_segment(self):
        prompt = CASES.prompt()

        assert f"<solution>\n{CASES.SOLVE}\n</solution>" in prompt
        assert prompt.count(CASES.SOLVE) == 1

    def test_math_rubric_keeps_its_computation_check(self):
        math_text = Rubric().text()

        assert "arithmetic, signs, units" in math_text
        assert "arithmetic, signs, units" not in (
            DomainPolicyCatalog().for_domain(RewardDomain.QA).rubric.text()
        )

    def test_normalized_exact_match_judge_applies_the_upstream_surface_rules(self):
        judge = NormalizedExactMatchJudge()

        assert judge.is_correct("The Eiffel Tower!", "  eiffel   tower ")
        assert judge.is_correct("A cat, an apple, the dog", "cat apple dog")
        assert judge.is_correct("don't", "dont")
        assert judge.is_correct("U.S.A.", "usa")
        assert not judge.is_correct("cats", "cat")

    def test_normalized_exact_match_judge_rejects_empty_and_extra_explanations(self):
        judge = NormalizedExactMatchJudge()

        assert not judge.is_correct("4", "")
        assert not judge.is_correct("4", "   ")
        assert not judge.is_correct("", "")
        assert not judge.is_correct("the", "a")
        assert not judge.is_correct("Paris", "Paris is the capital of France")
        assert not judge.is_correct("Paris", "The answer is Paris")

    def test_normalized_exact_match_judge_rejects_math_equivalence(self):
        judge = NormalizedExactMatchJudge()

        assert not judge.is_correct("4", "2 + 2")
        assert not judge.is_correct("4", "4.0")

    def test_qa_reward_entry_grades_2_plus_2_wrong_without_math_verify(self):
        monkeypatch = self._monkeypatch()
        forbidden = ForbiddenMathVerify()
        monkeypatch.setattr("cygnus.reward.rules.verify", forbidden)
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is 2 + 2?",
            solve_segment="<think>2 + 2 = 4</think><answer>2 + 2</answer>",
            gold_answer="4",
        )
        scorer = FakeScorer(
            scores={
                "r1": "<analysis>checking</analysis><confidence>0.8</confidence>"
            }
        )
        entry = RewardEntry.create(
            scorer,
            RewardConfig(
                ConfidenceSource.SCORING_SEGMENT,
                domain=RewardDomain.QA,
            ),
        )

        result = entry.score_batch([record])

        reward = result.entries[0]
        assert reward.diagnostic.format == 1
        assert reward.diagnostic.outcome == 0
        assert reward.diagnostic.confidence == pytest.approx(0.8)
        assert reward.diagnostic.parse_status is ParseStatus.SUCCESS
        assert reward.diagnostic.brier_term == pytest.approx(0.36)
        assert reward.reward == pytest.approx(0.68)
        assert "<solution>\n<think>2 + 2 = 4</think><answer>2 + 2</answer>\n</solution>" in scorer.score_requests[0].prompt
        assert "entail" in scorer.score_requests[0].prompt.lower()
        assert forbidden.calls == 0

    def test_qa_reward_entry_accepts_normalized_exact_match(self):
        record = RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="Which tower is in Paris?",
            solve_segment="<think>Paris.</think><answer>The Eiffel Tower!</answer>",
            gold_answer="eiffel tower",
        )
        scorer = FakeScorer(
            scores={"r1": "<analysis>ok</analysis><confidence>0.8</confidence>"}
        )
        entry = RewardEntry.create(
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT, domain="qa"),
        )

        result = entry.score_batch([record])

        reward = result.entries[0]
        assert reward.diagnostic.outcome == 1
        assert reward.diagnostic.brier_term == pytest.approx(0.96)
        assert reward.reward == pytest.approx(1.48)

    def test_qa_reward_entry_missing_answer_tag_is_format_invalid(self):
        reward = QA_ENTRY.score("<think>still thinking</think>", "4")

        assert reward.diagnostic.format == 0
        assert reward.diagnostic.outcome == 0
        assert reward.diagnostic.brier_term == pytest.approx(0.0)
        assert reward.reward == pytest.approx(0.0)

    def test_qa_reward_entry_empty_answer_tag_is_wrong_not_imputed(self):
        reward = QA_ENTRY.score(
            "<think>2 + 2 = 4</think><answer></answer>",
            "4",
        )

        assert reward.diagnostic.format == 1
        assert reward.diagnostic.outcome == 0
        assert reward.reward == pytest.approx(0.68)

    def test_qa_reward_entry_extra_explanation_is_wrong(self):
        reward = QA_ENTRY.score(
            "<think>2 + 2 = 4</think><answer>the answer is 4</answer>",
            "4",
        )

        assert reward.diagnostic.format == 1
        assert reward.diagnostic.outcome == 0
        assert reward.reward == pytest.approx(0.68)

    def test_reward_entry_factory_assembles_the_qa_policy_from_domain_or_env(self):
        monkeypatch = self._monkeypatch()
        monkeypatch.delenv("CYGNUS_REWARD_DOMAIN", raising=False)
        explicit = RewardEntryFactory(domain="qa")

        assert explicit.domain() is RewardDomain.QA
        assert explicit.config(ConfidenceSource.SCORING_SEGMENT).domain is RewardDomain.QA
        policy = explicit.policy()
        assert isinstance(policy.rubric, QaRubric)
        assert isinstance(policy.outcome_judge, NormalizedExactMatchJudge)

        monkeypatch.setenv("CYGNUS_REWARD_DOMAIN", "qa")
        from_environment = RewardEntryFactory()
        assert from_environment.domain() is RewardDomain.QA
        assert isinstance(from_environment.policy().rubric, QaRubric)
        assert isinstance(
            from_environment.policy().outcome_judge, NormalizedExactMatchJudge
        )

    def test_reward_entry_factory_accepts_the_normalized_exact_match_judge_name(self):
        factory = RewardEntryFactory(
            domain="qa", outcome_judge="normalized_exact_match"
        )

        assert isinstance(factory.policy().outcome_judge, NormalizedExactMatchJudge)
