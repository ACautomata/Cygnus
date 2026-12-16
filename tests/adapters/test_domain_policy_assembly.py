"""Production assembly shares one domain policy across scoring and replay."""

import asyncio
from types import SimpleNamespace

import pytest

from cygnus.adapters.deferred_scoring import (
    DeferredScoringConfig,
    DeferredScoringFactory,
    DeferredScoringPass,
)
from cygnus.adapters.reward_entry import RewardEntryFactory
from cygnus.adapters.rubric_agent_loop import RubricAgentLoop
from cygnus.adapters.verl_reward import GroupScoreCoordinator
from cygnus.reward.model import ConfidenceSource, RewardDomain
from cygnus.reward.policy import DomainPolicy
from cygnus.reward.rubric import Rubric
from tests.adapters.test_deferred_scoring import (
    DeferredRowFactory,
    FixedRowSource,
    RecordingDiagnostics,
    RecordingEvidence,
    RecordingScoringRunner,
    RecordingSink,
)
from tests.adapters.test_recorded_call_sites import (
    ConfigOnlyEntryFactory,
    GroupCoordinatorHarness,
)
from tests.adapters.test_rubric_agent_loop import FakeTokenizer


class AlwaysIncorrectJudge:
    """Alternative outcome judge that marks a rollout incorrect."""

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        return False


class PolicyFactory:
    """Entry factory configured with an explicit domain policy."""

    def __init__(self, policy: DomainPolicy, **kwargs):
        self._policy = policy
        self._config_factory = RewardEntryFactory(**kwargs)

    def config(
        self, source, shape=None, tau=None, domain=None
    ):
        return self._config_factory.config(
            source, shape=shape, tau=tau, domain=domain
        )

    def policy(self, domain=None) -> DomainPolicy:
        return self._policy


class AssemblyCases:
    """Fixtures for production domain-policy assembly."""

    def trainer(self) -> SimpleNamespace:
        return SimpleNamespace(
            llm_server_manager=SimpleNamespace(get_client=lambda client_cls: None),
            tokenizer=FakeTokenizer({}),
            config=SimpleNamespace(data={}),
        )

    def alternative_policy(self) -> DomainPolicy:
        math_policy = RewardEntryFactory().policy()
        return DomainPolicy(
            rubric=math_policy.rubric,
            outcome_judge=AlwaysIncorrectJudge(),
        )

    def deferred_pass(self, entry_factory) -> DeferredScoringPass:
        return DeferredScoringPass(
            config=DeferredScoringConfig(
                enabled=True, evidence_dir="", diagnostics_dir=""
            ),
            runner=RecordingScoringRunner({"g1:0": 0.8}),
            source=FixedRowSource([DeferredRowFactory().make("g1", 0)]),
            sink=RecordingSink(),
            evidence=RecordingEvidence(),
            diagnostics=RecordingDiagnostics(),
            entry_factory=entry_factory,
        )


CASES = AssemblyCases()


class TestDomainPolicyAssembly:
    def test_factory_defaults_to_math_domain(self, monkeypatch):
        monkeypatch.delenv("CYGNUS_REWARD_DOMAIN", raising=False)

        assert RewardEntryFactory().domain() is RewardDomain.MATH
        config = RewardEntryFactory().config(ConfidenceSource.SCORING_SEGMENT)
        assert config.domain is RewardDomain.MATH

    def test_factory_rejects_an_unknown_domain_from_argument_or_environment(
        self, monkeypatch
    ):
        with pytest.raises(ValueError) as explicit_error:
            RewardEntryFactory(domain="unknown")
        assert "domain" in str(explicit_error.value)

        monkeypatch.setenv("CYGNUS_REWARD_DOMAIN", "unknown")
        with pytest.raises(ValueError) as env_error:
            RewardEntryFactory().config(ConfidenceSource.SCORING_SEGMENT)
        assert "domain" in str(env_error.value)

    def test_factory_rejects_an_unknown_outcome_judge_type(self):
        with pytest.raises(ValueError) as excinfo:
            RewardEntryFactory(outcome_judge="semantic-llm")
        assert "outcome" in str(excinfo.value)

    def test_agent_loop_scoring_runner_uses_the_assembly_policy(self, monkeypatch):
        monkeypatch.delenv("CYGNUS_REWARD_DOMAIN", raising=False)
        loop = RubricAgentLoop(
            trainer_config=None,
            server_manager=None,
            tokenizer=FakeTokenizer({}),
            processor=None,
            dataset_cls=None,
            data_config=None,
            solve_loop=object(),
        )
        assert isinstance(loop.scoring_runner.rubric, Rubric)

    def test_deferred_factory_wires_the_same_policy_to_scoring_and_replay(
        self, monkeypatch
    ):
        monkeypatch.delenv("CYGNUS_REWARD_DOMAIN", raising=False)
        monkeypatch.setattr(
            DeferredScoringFactory,
            "_client_class",
            lambda self: object,
        )
        pass_ = DeferredScoringFactory().create(
            CASES.trainer(),
            DeferredScoringConfig(
                enabled=True, evidence_dir="", diagnostics_dir=""
            ),
        )
        assert pass_.scoring_policy.rubric is pass_.runner.scoring.rubric
        assert pass_.scoring_policy.outcome_judge is not None

    def test_deferred_pass_replays_with_the_injected_policy(self):
        factory = PolicyFactory(CASES.alternative_policy())
        pass_ = CASES.deferred_pass(factory)

        pass_.run(object(), trainer_step=5)

        entry = pass_.sink.calls[0][2][0]
        assert entry.diagnostic.outcome == 0
        assert entry.reward == pytest.approx(0.68)

    def test_group_coordinator_replays_with_the_injected_policy(self):
        factory = PolicyFactory(CASES.alternative_policy())
        coordinator = GroupCoordinatorHarness().coordinator(factory)

        async def scenario():
            return await asyncio.gather(
                coordinator.score(GroupCoordinatorHarness().row("g1:0")),
                coordinator.score(GroupCoordinatorHarness().row("g1:1")),
            )

        rewards = asyncio.run(scenario())
        assert [item.diagnostic.outcome for item in rewards] == [0, 0]
        assert [item.reward for item in rewards] == [
            pytest.approx(0.68),
            pytest.approx(0.68),
        ]

    def test_config_only_factory_double_still_works_without_policy_method(self):
        factory = ConfigOnlyEntryFactory()
        coordinator = GroupCoordinatorHarness().coordinator(factory)

        async def scenario():
            return await asyncio.gather(
                coordinator.score(GroupCoordinatorHarness().row("g1:0")),
                coordinator.score(GroupCoordinatorHarness().row("g1:1")),
            )

        rewards = asyncio.run(scenario())
        assert [item.reward for item in rewards] == [
            pytest.approx(1.48),
            pytest.approx(1.48),
        ]
