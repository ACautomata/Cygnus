import pytest

from cygnus.reward.calibration import Calibrator
import unittest

CALIBRATOR = Calibrator()


class TestCalibration(unittest.TestCase):
    def test_auroc_is_one_for_perfect_ordering(self):
        confidences = [0.9, 0.8, 0.3, 0.1]
        outcomes = [1, 1, 0, 0]
        assert CALIBRATOR.auroc(confidences, outcomes) == pytest.approx(1.0)

    def test_auroc_is_zero_for_reversed_ordering(self):
        confidences = [0.1, 0.2, 0.8, 0.9]
        outcomes = [1, 1, 0, 0]
        assert CALIBRATOR.auroc(confidences, outcomes) == pytest.approx(0.0)

    def test_auroc_counts_tied_pairs_as_half(self):
        assert CALIBRATOR.auroc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
        assert CALIBRATOR.auroc(
            [0.5, 0.5, 0.9, 0.1], [1, 0, 1, 0]
        ) == pytest.approx(0.875)

    def test_auroc_is_undefined_with_one_class(self):
        assert CALIBRATOR.auroc([0.2, 0.4], [1, 1]) is None
        assert CALIBRATOR.auroc([0.2, 0.4], [0, 0]) is None

    def test_brier_score_is_the_mean_squared_error(self):
        confidences = [1.0, 0.0, 1.0, 0.0]
        outcomes = [1, 0, 0, 1]
        assert CALIBRATOR.brier_score(confidences, outcomes) == pytest.approx(0.5)

    def test_brier_score_matches_a_worked_example(self):
        confidences = [0.9, 0.8, 0.3, 0.1]
        outcomes = [1, 1, 0, 0]
        assert CALIBRATOR.brier_score(confidences, outcomes) == pytest.approx(0.0375)

    def test_ece_matches_a_worked_example(self):
        confidences = [0.9, 0.8, 0.3, 0.1]
        outcomes = [1, 1, 0, 0]
        assert CALIBRATOR.expected_calibration_error(
            confidences, outcomes
        ) == pytest.approx(0.175)

    def test_ece_puts_one_in_the_last_bin(self):
        assert CALIBRATOR.expected_calibration_error([1.0], [1]) == pytest.approx(0.0)
        assert CALIBRATOR.expected_calibration_error([1.0], [0]) == pytest.approx(1.0)

    def test_ece_puts_zero_in_the_first_bin(self):
        assert CALIBRATOR.expected_calibration_error([0.0], [0]) == pytest.approx(0.0)
        assert CALIBRATOR.expected_calibration_error([0.0], [1]) == pytest.approx(1.0)

    def test_metrics_are_undefined_for_empty_input(self):
        assert CALIBRATOR.auroc([], []) is None
        assert CALIBRATOR.brier_score([], []) is None
        assert CALIBRATOR.expected_calibration_error([], []) is None

    def test_report_aggregates_confidences_and_outcomes(self):
        confidences = [0.9, 0.8, 0.3, 0.1]
        outcomes = [1, 1, 0, 0]
        report = CALIBRATOR.report(confidences, outcomes)
        assert report.n == 4
        assert report.auroc == pytest.approx(1.0)
        assert report.brier_score == pytest.approx(0.0375)
        assert report.ece == pytest.approx(0.175)

    def test_report_skips_missing_confidences(self):
        report = CALIBRATOR.report([0.9, None, 0.1], [1, 1, 0])
        assert report.n == 2
        assert report.auroc == pytest.approx(1.0)
        assert report.brier_score == pytest.approx(0.01)
        assert report.ece == pytest.approx(0.1)

    def test_report_is_undefined_for_empty_or_all_missing_input(self):
        empty = CALIBRATOR.report([], [])
        missing = CALIBRATOR.report([None, None], [1, 0])
        for report in (empty, missing):
            assert report.n == 0
            assert report.auroc is None
            assert report.brier_score is None
            assert report.ece is None

    def test_report_matches_the_individual_metrics(self):
        confidences = [0.7, 0.2, 0.9, None, 0.4]
        outcomes = [1, 0, 1, 0, 0]
        report = CALIBRATOR.report(confidences, outcomes)
        present_confidences = [0.7, 0.2, 0.9, 0.4]
        present_outcomes = [1, 0, 1, 0]
        assert report.n == 4
        assert report.auroc == CALIBRATOR.auroc(
            present_confidences, present_outcomes
        )
        assert report.brier_score == CALIBRATOR.brier_score(
            present_confidences, present_outcomes
        )
        assert report.ece == CALIBRATOR.expected_calibration_error(
            present_confidences, present_outcomes
        )

    def test_report_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError):
            CALIBRATOR.report([0.5, 0.5], [1])
        with pytest.raises(ValueError):
            CALIBRATOR.report([0.5, None], [1])
