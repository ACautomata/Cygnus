"""The bimodal entry never hands the shape a missing confidence.

``BimodalRewardShape.compose`` raises when it is asked to score a format-valid
rollout without a confidence. Under the scoring-segment source the imputation
step fills every failed parse, including a group where every parse and re-ask
failed (the group mean has no value, so the parser's 0.5 default applies), so
that state never reaches the shape. These tests pin the fallback that keeps the
reward worker alive, and that the diagnostic records the tau its config carried.
"""

import pytest

from cygnus.reward.model import ParseStatus
from tests.reward.fakes import FakeScorer
from tests.reward.test_entry_bimodal import (
    BimodalEntryHarness,
    BimodalRollouts,
    scenario,
)
import unittest


class TestBimodalEntryDegenerate(unittest.TestCase):

    def test_bimodal_entry_imputes_a_group_where_every_confidence_failed(self):
        rollouts = BimodalRollouts()
        records = [rollouts.make("r1", "g1"), rollouts.make("r2", "g1")]
        scorer = FakeScorer(
            scores={
                "r1": "<analysis>bad</analysis>",
                "r2": "<analysis>bad</analysis>",
            },
            reasks={"r1": "bad", "r2": "bad"},
        )

        result = BimodalEntryHarness().score(records, scorer, scenario.bimodal_config())

        assert [entry.diagnostic.parse_status for entry in result.entries] == [
            ParseStatus.IMPUTED,
            ParseStatus.IMPUTED,
        ]
        assert [
            entry.diagnostic.confidence for entry in result.entries
        ] == pytest.approx([0.5, 0.5])
        assert all(entry.diagnostic.gate is not None for entry in result.entries)
        assert all(entry.reward > 0.0 for entry in result.entries)

    def test_bimodal_entry_records_the_tau_its_config_carried(self):
        record = BimodalRollouts().make("r1", "g1")
        scorer = FakeScorer(scores={"r1": "<confidence>0.8</confidence>"})

        result = BimodalEntryHarness().score(
            [record], scorer, scenario.bimodal_config(tau=0.35)
        )

        assert result.entries[0].diagnostic.reward_tau == pytest.approx(0.35)
