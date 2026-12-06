import pytest

from cygnus.reward.calibration import (
    auroc,
    brier_score,
    expected_calibration_error,
)


def test_auroc_is_one_for_perfect_ordering():
    confidences = [0.9, 0.8, 0.3, 0.1]
    outcomes = [1, 1, 0, 0]
    assert auroc(confidences, outcomes) == pytest.approx(1.0)


def test_auroc_is_zero_for_reversed_ordering():
    confidences = [0.1, 0.2, 0.8, 0.9]
    outcomes = [1, 1, 0, 0]
    assert auroc(confidences, outcomes) == pytest.approx(0.0)


def test_auroc_counts_tied_pairs_as_half():
    assert auroc([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
    assert auroc([0.5, 0.5, 0.9, 0.1], [1, 0, 1, 0]) == pytest.approx(0.875)


def test_auroc_is_undefined_with_one_class():
    assert auroc([0.2, 0.4], [1, 1]) is None
    assert auroc([0.2, 0.4], [0, 0]) is None


def test_brier_score_is_the_mean_squared_error():
    confidences = [1.0, 0.0, 1.0, 0.0]
    outcomes = [1, 0, 0, 1]
    assert brier_score(confidences, outcomes) == pytest.approx(0.5)


def test_brier_score_matches_a_worked_example():
    confidences = [0.9, 0.8, 0.3, 0.1]
    outcomes = [1, 1, 0, 0]
    assert brier_score(confidences, outcomes) == pytest.approx(0.0375)


def test_ece_matches_a_worked_example():
    confidences = [0.9, 0.8, 0.3, 0.1]
    outcomes = [1, 1, 0, 0]
    assert expected_calibration_error(confidences, outcomes) == pytest.approx(0.175)


def test_ece_puts_one_in_the_last_bin():
    assert expected_calibration_error([1.0], [1]) == pytest.approx(0.0)
    assert expected_calibration_error([1.0], [0]) == pytest.approx(1.0)


def test_ece_puts_zero_in_the_first_bin():
    assert expected_calibration_error([0.0], [0]) == pytest.approx(0.0)
    assert expected_calibration_error([0.0], [1]) == pytest.approx(1.0)


def test_metrics_are_undefined_for_empty_input():
    assert auroc([], []) is None
    assert brier_score([], []) is None
    assert expected_calibration_error([], []) is None
