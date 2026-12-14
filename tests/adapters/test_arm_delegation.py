"""The reward arm defers its reward rules to the kernel's own config.

The adapter used to restate ``bimodal needs a confidence source`` and
``tau > 0``. It now constructs a ``RewardConfig``, so the two must raise the
same error for the same input. These tests pin that equivalence so the rules
cannot drift apart again.
"""

import pytest

from cygnus.adapters.verl_config import RewardArm
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)


def kernel_error(**kwargs):
    with pytest.raises(ValueError) as excinfo:
        RewardConfig(**kwargs)
    return str(excinfo.value)


def arm_error(**kwargs):
    with pytest.raises(ValueError) as excinfo:
        RewardArm(name="b", **kwargs)
    return str(excinfo.value)


@pytest.mark.parametrize("tau", [0.0, -0.2])
def test_arm_reports_the_kernel_message_for_a_non_positive_tau(tau):
    expected = kernel_error(
        confidence_source=ConfidenceSource.SCORING_SEGMENT,
        reward_shape=RewardShapeKind.BIMODAL,
        reward_tau=tau,
    )
    actual = arm_error(
        reward_shape=RewardShapeKind.BIMODAL,
        reward_tau=tau,
        confidence_source=ConfidenceSource.SCORING_SEGMENT,
    )

    assert actual == expected
    assert str(tau) in actual


def test_arm_reports_the_kernel_message_for_bimodal_without_a_source():
    expected = kernel_error(
        confidence_source=ConfidenceSource.NONE,
        reward_shape=RewardShapeKind.BIMODAL,
        reward_tau=0.2,
    )
    actual = arm_error(
        reward_shape=RewardShapeKind.BIMODAL,
        reward_tau=0.2,
        confidence_source=ConfidenceSource.NONE,
    )

    assert actual == expected


def test_arm_still_normalizes_its_own_types():
    arm = RewardArm(
        name="b",
        reward_shape="bimodal",
        reward_tau=1,
        confidence_source="scoring_segment",
    )

    assert arm.reward_shape is RewardShapeKind.BIMODAL
    assert arm.reward_tau == 1.0
    assert arm.confidence_source is ConfidenceSource.SCORING_SEGMENT
