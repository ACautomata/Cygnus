"""Exact two-action witnesses for the frozen-group and update identities."""

import unittest
from fractions import Fraction as F
from itertools import product

import pytest

from cygnus.audit.estimator import BaselineKind, ConfidenceLaw
from cygnus.audit.model import AuditDeclarationError, SolveSegment
from cygnus.audit.policy_optimization import (
    ActionStatistics,
    FrozenGroupEnumerator,
    PolicyAction,
    PolicyActionSpace,
    PolicyDistribution,
)


class TestPolicyIdentities(unittest.TestCase):
    def _uniform_policy(self):
        law = ConfidenceLaw(((F(1), F(1)),))
        space = PolicyActionSpace(tuple(
            PolicyAction(name, SolveSegment(name), law) for name in ("low", "high")
        ))
        return PolicyDistribution(space, (F(1, 2), F(1, 2)))

    def test_exact_group_expectations(self):
        uniform_policy = self._uniform_policy()
        for kind, signal in (
            (BaselineKind.LEAVE_ONE_OUT, F(1, 4)),
            (BaselineKind.SELF_INCLUSIVE, F(1, 8)),
            (BaselineKind.SCALE_COMPENSATED, F(0)),
        ):
            groups = [
                FrozenGroupEnumerator.group_gradient(
                    uniform_policy, indices, tuple(map(F, indices)), kind
                )
                for indices in product(range(2), repeat=2)
            ]
            assert tuple(sum(column) / 4 for column in zip(*groups)) == (-signal, signal)

    def test_target_and_projected_step(self):
        uniform_policy = self._uniform_policy()
        statistics = (
            ActionStatistics("low", "low", F(0), F(0), F(1), F(1)),
            ActionStatistics("high", "high", F(1), F(1), F(1), F(0)),
        )
        target = FrozenGroupEnumerator.policy_gradient_target(uniform_policy, statistics)
        assert target == {"low": -F(1, 4), "high": F(1, 4)}
        for step, gain, clipped in (
            (F(2), F(1, 4), ()),
            (F(4), F(1, 2), ("low",)),
            (F(5), F(1, 2), ("low",)),
        ):
            updated, removed = uniform_policy.updated(target, step)
            # The objective equals the high action's mass, initially 1/2.
            assert updated.values == (F(1, 2) - gain, F(1, 2) + gain)
            assert removed == clipped
        with pytest.raises(AuditDeclarationError, match="zero total weight"):
            uniform_policy.updated({"low": F(-1), "high": F(-1)}, F(1))
