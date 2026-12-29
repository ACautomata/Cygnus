"""Domain-policy selection at the kernel and production assembly seams."""
import unittest

import pytest

from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardDomain,
    RolloutRecord,
)
from cygnus.reward.policy import DomainPolicy, DomainPolicyCatalog
from cygnus.reward.recorded import RecordedBatchScoring, RolloutScoreRecording
from cygnus.reward.rubric import ChatTurn, Rubric, ScoringRequest
from cygnus.reward.rules import OutcomeJudge
from tests.reward.fakes import FakeScorer


class AlwaysIncorrectJudge:
    """Alternative outcome policy used to observe policy replacement."""

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        return False


class AlternativeRubric:
    """Alternative rubric policy that marks its scoring prompt."""

    def scoring_request(self, record: RolloutRecord) -> ScoringRequest:
        request = Rubric().scoring_request(record)
        return ScoringRequest(
            record=request.record,
            turns=(
                ChatTurn(
                    role="user",
                    content="ALTERNATIVE RUBRIC\n" + request.prompt,
                ),
            ),
        )


class DomainPolicyCases:
    """Fixtures for kernel domain-policy behavior."""

    def rollout(
        self, answer: str = "The answer is 42", gold: str = "42"
    ) -> RolloutRecord:
        return RolloutRecord(
            rollout_id="r1",
            group_id="g1",
            question="What is six times seven?",
            solve_segment=f"<think>multiplying</think><answer>{answer}</answer>",
            gold_answer=gold,
        )

    def scorer(self) -> FakeScorer:
        return FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

    def alternative_policy(self) -> DomainPolicy:
        return DomainPolicy(
            rubric=AlternativeRubric(),
            outcome_judge=AlwaysIncorrectJudge(),
        )


CASES = DomainPolicyCases()


class TestDomainPolicy(unittest.TestCase):
    def test_reward_config_defaults_to_the_math_domain(self):
        config = RewardConfig(ConfidenceSource.SCORING_SEGMENT)

        assert config.domain is RewardDomain.MATH

    def test_reward_config_rejects_an_unknown_domain_at_construction(self):
        with pytest.raises(ValueError) as excinfo:
            RewardConfig(ConfidenceSource.SCORING_SEGMENT, domain="hotpotqa")

        assert "domain" in str(excinfo.value)
        assert "hotpotqa" in str(excinfo.value)

    def test_catalog_builds_the_math_policy_with_rubric_and_math_verify(self):
        policy = DomainPolicyCatalog().for_domain(RewardDomain.MATH)

        assert isinstance(policy.rubric, Rubric)
        assert isinstance(policy.outcome_judge, OutcomeJudge)
        assert policy.outcome_judge.is_correct("42", "The answer is 42") is True

    def test_catalog_rejects_an_unknown_domain(self):
        with pytest.raises(ValueError) as excinfo:
            DomainPolicyCatalog().for_domain("unknown-domain")

        assert "domain" in str(excinfo.value)
        assert "unknown-domain" in str(excinfo.value)

    def test_reward_entry_create_uses_the_configured_domain_policy(self):
        record = CASES.rollout()
        scorer = CASES.scorer()

        default_result = RewardEntry.create(
            scorer, RewardConfig(ConfidenceSource.SCORING_SEGMENT)
        ).score_batch([record])
        custom_result = RewardEntry.create(
            scorer,
            RewardConfig(ConfidenceSource.SCORING_SEGMENT),
            policy=CASES.alternative_policy(),
        ).score_batch([record])

        assert default_result.entries[0].diagnostic.outcome == 1
        assert default_result.entries[0].reward == pytest.approx(1.48)
        assert "ALTERNATIVE RUBRIC" in scorer.score_requests[-1].prompt
        assert custom_result.entries[0].diagnostic.outcome == 0
        assert custom_result.entries[0].reward == pytest.approx(0.68)

    def test_recorded_batch_scoring_uses_an_injected_domain_policy(self):
        record = CASES.rollout()
        recordings = {"r1": RolloutScoreRecording(score_text="<confidence>0.8</confidence>")}
        config = RewardConfig(ConfidenceSource.SCORING_SEGMENT)

        default_result = RecordedBatchScoring(config).score([record], recordings)
        custom_result = RecordedBatchScoring(
            config,
            policy=CASES.alternative_policy(),
        ).score([record], recordings)

        assert default_result.entries[0].reward == pytest.approx(1.48)
        assert custom_result.entries[0].diagnostic.outcome == 0
        assert custom_result.entries[0].reward == pytest.approx(0.68)
