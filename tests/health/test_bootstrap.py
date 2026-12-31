"""Worked examples for the public question-cluster paired bootstrap seam."""

from dataclasses import replace

import pytest

from cygnus.health.bootstrap import (
    BootstrapConfig,
    HealthBootstrapRollout,
    PercentileInterval,
    QuestionClusterPairedBootstrap,
)
import unittest


class ClusterFixture:
    """Two questions, one with two rollouts and one with a missing pair."""

    def build(self):
        before = (
            HealthBootstrapRollout("q0", 0, 0, 0.2),
            HealthBootstrapRollout("q0", 1, 1, 0.8),
            HealthBootstrapRollout("q1", 0, 0, 0.4),
            HealthBootstrapRollout("q1", 1, 0, 0.6),
        )
        after = (
            HealthBootstrapRollout("q0", 0, 1, 0.4),
            HealthBootstrapRollout("q0", 1, 1, 0.6),
            HealthBootstrapRollout("q1", 0, 0, 0.5),
        )
        return before, after


class TestBootstrap(unittest.TestCase):

    def test_fixed_seed_samples_whole_questions_and_never_imputes_missing_pairs(self):
        before, after = ClusterFixture().build()

        report = QuestionClusterPairedBootstrap().compare(
            before,
            after,
            BootstrapConfig(seed=0, resample_count=4, confidence_level=2 / 3),
        )

        # random.Random(0) draws q1,q1; q0,q1; q1,q1; q1,q1.
        # q0's two complete pairs therefore always move together. q1 has only
        # rollout 0 paired; its missing rollout 1 is not an incorrect outcome.
        assert report.effective_cluster_count == 2
        assert report.paired_cluster_count == 2
        assert report.before_rollout_count == 4
        assert report.after_rollout_count == 3
        assert report.effective_rollout_count == 3
        assert report.missing_before_count == 0
        assert report.missing_after_count == 1
        assert report.metrics["accuracy"].observed == pytest.approx(1 / 3)
        assert report.metrics["accuracy"].lower == 0.0
        assert report.metrics["accuracy"].upper == pytest.approx(1 / 3)
        assert report.metrics["accuracy"].defined_count == 4
        assert report.metrics["accuracy"].undefined_count == 0
        assert report.pair_key == "(question_hash, rollout_index)"
        assert report.cluster_key == "question_hash"

    def test_duplicate_rollout_identities_are_rejected(self):
        record = HealthBootstrapRollout("q0", 0, 0, 0.5)

        with pytest.raises(ValueError, match="duplicate checkpoint rollout identity"):
            QuestionClusterPairedBootstrap().compare(
                [record, replace(record, outcome=1)], []
            )

    def test_calibration_differences_reuse_calibrator_and_exclude_undefined_resamples(self):
        before, after = ClusterFixture().build()

        report = QuestionClusterPairedBootstrap().compare(
            before,
            after,
            BootstrapConfig(seed=0, resample_count=4, confidence_level=2 / 3),
        )

        # Original before Brier = (.04 + .04 + .16) / 3 = .08.
        # Original after Brier = (.36 + .16 + .25) / 3 = .77 / 3.
        # q1-only resamples have difference .25 - .16 = .09; q0/q1 has
        # difference .77 / 3 - .08. q1-only and q0-only leave one AUROC undefined.
        assert report.metrics["brier"].observed == pytest.approx(0.77 / 3 - 0.08)
        assert report.metrics["brier"].lower == pytest.approx(0.09)
        assert report.metrics["brier"].upper == pytest.approx(0.77 / 3 - 0.08)
        assert report.metrics["brier"].defined_count == 4
        assert report.metrics["brier"].undefined_count == 0
        assert report.metrics["auroc"].observed == -0.5
        assert report.metrics["auroc"].lower == -0.5
        assert report.metrics["auroc"].upper == -0.5
        assert report.metrics["auroc"].defined_count == 1
        assert report.metrics["auroc"].undefined_count == 3
        assert report.metrics["ece"].defined_count == 4
        assert report.metrics["ece"].undefined_count == 0

    def test_nearest_rank_interval_uses_the_25th_and_975th_order_statistics(self):
        values = [float(index) for index in range(1000, 0, -1)]

        result = PercentileInterval().report(values, 0, 0.95)

        assert result.lower == 25.0
        assert result.upper == 975.0
        assert result.observed is None

    def test_fixed_configuration_has_identical_json_values(self):
        before, after = ClusterFixture().build()
        service = QuestionClusterPairedBootstrap()
        config = BootstrapConfig(seed=91, resample_count=8, confidence_level=0.9)

        first = service.compare(before, after, config).as_row()
        second = service.compare(before, after, config).as_row()

        assert first == second
        assert first["seed"] == 91
        assert first["resample_count"] == 8
        assert first["confidence_level"] == 0.9
        assert first["metrics"]["auroc"]["undefined_count"] >= 0

    def test_no_complete_pairs_cannot_fabricate_an_interval(self):
        before = (HealthBootstrapRollout("q0", 0, 0, 0.5),)
        after = (HealthBootstrapRollout("q0", 1, 1, 0.5),)

        with pytest.raises(ValueError, match="insufficient paired evidence"):
            QuestionClusterPairedBootstrap().compare(before, after)

    def test_single_cluster_repeats_every_rollout_and_both_missing_directions(self):
        before = (
            HealthBootstrapRollout("q0", 0, 0, 0.2),
            HealthBootstrapRollout("q0", 1, 1, None),
        )
        after = (
            HealthBootstrapRollout("q0", 0, 1, 0.4),
            HealthBootstrapRollout("q0", 2, 0, 0.9),
        )

        report = QuestionClusterPairedBootstrap().compare(
            before,
            after,
            BootstrapConfig(seed=7, resample_count=3, confidence_level=0.9),
        )

        assert report.effective_cluster_count == 1
        assert report.effective_rollout_count == 1
        assert report.missing_after_count == 1
        assert report.missing_before_count == 1
        assert report.effective_calibration_rollout_counts == {
            "before": 1,
            "after": 1,
        }
        assert report.metrics["accuracy"].observed == 1.0
        assert report.metrics["accuracy"].lower == 1.0
        assert report.metrics["accuracy"].upper == 1.0
        # The before rollout with confidence None remains a paired rollout; it is
        # not counted as a missing pair or silently given a calibration value.
        assert report.metrics["brier"].observed == pytest.approx(0.32)
