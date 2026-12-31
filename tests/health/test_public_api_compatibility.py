"""Public seams retain their results after moving the implementation inward."""

import unittest
from cygnus.adapters.health_comparison import (
    HealthComparisonReport as AdapterComparisonReport,
)
from cygnus.adapters.health_confidence import (
    HealthConfidenceAnalysis as AdapterConfidenceAnalysis,
)
from cygnus.health.comparison import HealthComparisonReport
from cygnus.health.confidence import HealthConfidenceAnalysis


class TestPublicApiCompatibility(unittest.TestCase):
    def test_moved_comparison_dto_is_the_same_public_contract(self):
        assert AdapterComparisonReport is HealthComparisonReport
        assert AdapterConfidenceAnalysis is HealthConfidenceAnalysis
