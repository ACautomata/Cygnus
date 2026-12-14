"""Reward entry factory adapter: config resolution and module exports."""

import pytest

from cygnus.adapters import verl_reward
from cygnus.adapters.reward_entry import RewardEntryFactory
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)


def test_reward_entry_factory_is_reexported_from_verl_reward():
    assert verl_reward.RewardEntryFactory is RewardEntryFactory


def test_factory_config_reads_shape_and_tau_from_the_environment(monkeypatch):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")

    config = RewardEntryFactory().config(
        ConfidenceSource.SCORING_SEGMENT
    )

    assert config == RewardConfig(
        ConfidenceSource.SCORING_SEGMENT,
        reward_shape=RewardShapeKind.BIMODAL,
        reward_tau=0.3,
    )


def test_factory_config_prefers_explicit_shape_and_tau_over_the_environment(
    monkeypatch,
):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")

    config = RewardEntryFactory().config(
        ConfidenceSource.SCORING_SEGMENT,
        shape="paper",
        tau=0.4,
    )

    assert config.reward_shape is RewardShapeKind.PAPER
    assert config.reward_tau == 0.4


def test_factory_config_prefers_constructor_defaults_over_the_environment(
    monkeypatch,
):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")

    config = RewardEntryFactory(shape="paper", tau=0.1).config(
        ConfidenceSource.SCORING_SEGMENT
    )

    assert config.reward_shape is RewardShapeKind.PAPER
    assert config.reward_tau == 0.1


def test_factory_create_builds_its_entry_from_the_resolved_config(
    monkeypatch,
):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "bimodal")
    monkeypatch.setenv("CYGNUS_REWARD_TAU", "0.3")
    factory = RewardEntryFactory()

    entry = factory.create(ConfidenceSource.SCORING_SEGMENT)
    config = factory.config(ConfidenceSource.SCORING_SEGMENT)

    assert entry.config == config


def test_factory_config_rejects_an_unreadable_environment_shape(monkeypatch):
    monkeypatch.setenv("CYGNUS_REWARD_SHAPE", "banana")

    with pytest.raises(ValueError) as excinfo:
        RewardEntryFactory().config(ConfidenceSource.SCORING_SEGMENT)

    assert "CYGNUS_REWARD_SHAPE" in str(excinfo.value)
    assert "banana" in str(excinfo.value)
