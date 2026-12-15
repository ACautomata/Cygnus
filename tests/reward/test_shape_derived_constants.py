"""The derived constants of the bimodal geometry are named and pinned.

Each constant is an independent fact about the four corners: it must survive a
refactor of how the gate or the shape is computed, so the expected values here
are arithmetic identities of the corner values, not calls into the shape.
"""

import pytest

from cygnus.reward.shape import (
    BIMODAL_DECISION_THRESHOLD,
    BIMODAL_PREMIUM_ZERO_GATE,
    BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE,
)


def test_the_decision_threshold_plus_the_premium_zero_gate_is_pinned():
    # p* + s* = (D_w + 0.6) / (D_c + D_w) = 1.85 / 2.05 for these corners.
    # It equals 1 only when both peaks are equal; here 1.5 != 1.3, so it is
    # the documented 0.9024, not an identity.
    assert BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE == pytest.approx(1.85 / 2.05)


def test_the_sum_is_the_two_named_parts_added_together():
    assert BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE == (
        BIMODAL_DECISION_THRESHOLD + BIMODAL_PREMIUM_ZERO_GATE
    )


def test_the_sum_is_not_one_for_this_unequal_peak_configuration():
    assert BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE == pytest.approx(
        0.9024390243902439
    )
    assert BIMODAL_THRESHOLD_PLUS_PREMIUM_ZERO_GATE != 1.0
