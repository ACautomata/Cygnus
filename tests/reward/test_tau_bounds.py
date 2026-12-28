"""The bimodal gate width is bounded, not merely positive.

An infinite or astronomically wide tau passes a ``> 0`` check and makes the
gate's normaliser underflow to zero, so the first reward divides by 0.0 after
the cluster is already up. The kernel and the gate both reject it, and the
widest accepted width stays inside the interval the gate normalises.
"""

import pytest

from cygnus.reward.model import MAX_REWARD_TAU, RewardConfig, RewardShapeKind
from cygnus.reward.shape import ConfidenceGate
import unittest


class TestTauBounds(unittest.TestCase):
    def test_the_config_rejects_a_width_it_cannot_normalise(self):
        for tau in [float("inf"), float("nan"), 1e300, 5e15, MAX_REWARD_TAU * 2]:
            with self.subTest(tau=tau):
                with pytest.raises(ValueError, match="reward_tau"):
                    RewardConfig(reward_shape=RewardShapeKind.BIMODAL, reward_tau=tau)

    def test_the_gate_rejects_a_width_it_cannot_normalise(self):
        for tau in [float("inf"), float("nan"), 1e300, 5e15, MAX_REWARD_TAU * 2]:
            with self.subTest(tau=tau):
                with pytest.raises(ValueError, match="tau"):
                    ConfidenceGate(tau=tau)

    def test_the_widest_accepted_width_still_normalises_the_gate(self):
        config = RewardConfig(
            reward_shape=RewardShapeKind.BIMODAL, reward_tau=MAX_REWARD_TAU
        )
        gate = ConfidenceGate(tau=config.reward_tau)

        assert gate.evaluate(0.0) == 0.0
        assert gate.evaluate(1.0) == 1.0
        assert 0.0 < gate.evaluate(0.5) < 1.0

    def test_a_non_positive_width_is_still_rejected(self):
        for tau in (0.0, -0.2):
            with pytest.raises(ValueError):
                RewardConfig(reward_shape=RewardShapeKind.BIMODAL, reward_tau=tau)
