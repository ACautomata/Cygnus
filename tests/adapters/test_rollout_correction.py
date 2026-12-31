import pytest
from cygnus.adapters.rollout_correction import ImportanceWeightDistribution
import unittest


class TestRolloutCorrection(unittest.TestCase):
    def test_quantiles_use_linear_interpolation_on_the_sorted_weights(self):
        summary = ImportanceWeightDistribution().summarize(
            [0.0, 0.5, 1.0, 1.5, 2.0]
        )

        assert summary["rollout_is_quantile_p01"] == pytest.approx(0.02)
        assert summary["rollout_is_quantile_p10"] == pytest.approx(0.2)
        assert summary["rollout_is_quantile_p25"] == pytest.approx(0.5)
        assert summary["rollout_is_quantile_p50"] == pytest.approx(1.0)
        assert summary["rollout_is_quantile_p75"] == pytest.approx(1.5)
        assert summary["rollout_is_quantile_p90"] == pytest.approx(1.8)
        assert summary["rollout_is_quantile_p99"] == pytest.approx(1.98)

    def test_histogram_uses_fixed_bins_with_the_last_bin_inclusive(self):
        summary = ImportanceWeightDistribution().summarize(
            [0.0, 0.5, 1.0, 1.5, 2.0]
        )

        assert summary["rollout_is_histogram_0.00_0.25"] == pytest.approx(0.2)
        assert summary["rollout_is_histogram_0.25_0.50"] == pytest.approx(0.0)
        assert summary["rollout_is_histogram_0.50_0.75"] == pytest.approx(0.2)
        assert summary["rollout_is_histogram_0.75_1.00"] == pytest.approx(0.0)
        assert summary["rollout_is_histogram_1.00_1.25"] == pytest.approx(0.2)
        assert summary["rollout_is_histogram_1.25_1.50"] == pytest.approx(0.0)
        assert summary["rollout_is_histogram_1.50_1.75"] == pytest.approx(0.2)
        assert summary["rollout_is_histogram_1.75_2.00"] == pytest.approx(0.2)

    def test_empty_weights_produce_no_distribution_keys(self):
        assert ImportanceWeightDistribution().summarize([]) == {}
