import pytest

from cygnus.adapters.metrics import ScoringCostReport
import unittest


class CostHarness:
    def make(self):
        summary = {
            "by_step": {
                "1": {
                    "n": 64,
                    "scoring_generate_sum_s": 10.0,
                    "solve_generate_sum_s": 30.0,
                },
                "2": {
                    "n": 64,
                    "scoring_generate_sum_s": 20.0,
                    "solve_generate_sum_s": 60.0,
                },
            }
        }
        metrics = [
            {
                "step": 1,
                "data": {"timing_s/step": 100.0, "timing_s/gen": 50.0},
            },
            {
                "step": 2,
                "data": {"timing_s/step": 200.0, "timing_s/gen": 100.0},
            },
        ]
        return summary, metrics


class TestScoringCosts(unittest.TestCase):

    def test_scoring_cost_report_joins_step_and_generation_times(self):
        summary, metrics = CostHarness().make()

        payload = ScoringCostReport().compute(summary, metrics)

        assert payload["steps"] == 2
        step = payload["by_step"]["1"]
        assert step["n"] == 64
        assert step["scoring_share_of_generation"] == pytest.approx(0.25)
        assert step["scoring_generate_s_per_rollout"] == pytest.approx(10.0 / 64)
        assert step["solve_generate_s_per_rollout"] == pytest.approx(30.0 / 64)
        assert step["step_time_s"] == pytest.approx(100.0)
        assert payload["overall"]["scoring_share_of_generation"] == pytest.approx(
            30.0 / 120.0
        )
        assert payload["overall"]["scoring_generate_s_per_rollout"] == pytest.approx(
            30.0 / 128
        )

    def test_scoring_cost_report_leaves_missing_timing_as_none(self):
        summary, _ = CostHarness().make()

        payload = ScoringCostReport().compute(summary, [])

        assert payload["by_step"]["1"]["step_time_s"] is None
        assert payload["by_step"]["1"]["gen_time_s"] is None
