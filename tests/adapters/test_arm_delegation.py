"""The reward arm defers its reward rules to the kernel's own config.

The adapter used to restate ``bimodal needs a confidence source`` and
``tau > 0``. It now constructs a ``RewardConfig``, so the two must raise the
same error for the same input. These tests pin that equivalence so the rules
cannot drift apart again.
"""
import unittest

import pytest

from cygnus.adapters.verl_config import RewardArm
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)


class ArmDelegationScenario:
    def kernel_error(self, **kwargs):
        with pytest.raises(ValueError) as excinfo:
            RewardConfig(**kwargs)
        return str(excinfo.value)

    def arm_error(self, **kwargs):
        with pytest.raises(ValueError) as excinfo:
            RewardArm(name="b", **kwargs)
        return str(excinfo.value)


scenario = ArmDelegationScenario()


class TestArmDelegation(unittest.TestCase):
    def test_arm_reports_the_kernel_message_for_a_non_positive_tau(self):
        for tau in [0.0, -0.2]:
            with self.subTest(tau=tau):
                expected = scenario.kernel_error(
                    confidence_source=ConfidenceSource.SCORING_SEGMENT,
                    reward_shape=RewardShapeKind.BIMODAL,
                    reward_tau=tau,
                )
                actual = scenario.arm_error(
                    reward_shape=RewardShapeKind.BIMODAL,
                    reward_tau=tau,
                    confidence_source=ConfidenceSource.SCORING_SEGMENT,
                )

                assert actual == expected
                assert str(tau) in actual

    def test_arm_reports_the_kernel_message_for_bimodal_without_a_source(self):
        expected = scenario.kernel_error(
            confidence_source=ConfidenceSource.NONE,
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=0.2,
        )
        actual = scenario.arm_error(
            reward_shape=RewardShapeKind.BIMODAL,
            reward_tau=0.2,
            confidence_source=ConfidenceSource.NONE,
        )

        assert actual == expected

    def test_arm_still_normalizes_its_own_types(self):
        arm = RewardArm(
            name="b",
            reward_shape="bimodal",
            reward_tau=1,
            confidence_source="scoring_segment",
        )

        assert arm.reward_shape is RewardShapeKind.BIMODAL
        assert arm.reward_tau == 1.0
        assert arm.confidence_source is ConfidenceSource.SCORING_SEGMENT
