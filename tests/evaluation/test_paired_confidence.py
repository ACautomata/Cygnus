"""Tests for the inner paired-confidence report rules."""


import pytest
from cygnus.evaluation.paired_confidence import (
    PairedConfidenceReporter,
    PairedEvidenceStatus,
    PathObservation,
    SolveIdentity,
)
from cygnus.health.bootstrap import BootstrapConfig
from cygnus.reward.confidence_paths import ConfidenceRequestPath
import unittest


MODEL = "rubric-rlcr-st"


TRAINING = ConfidenceRequestPath.TRAINING_PROMPT


FOLLOWUP = ConfidenceRequestPath.USER_FOLLOWUP


class ExampleObservations:
    """Builds the synthetic solves and path observations used by the tests."""

    def solve(
        self,
        example_id,
        question_hash,
        outcome,
        dataset="MATH-500",
        domain="id",
        model=MODEL,
    ):
        return SolveIdentity(
            model=model,
            dataset=dataset,
            domain=domain,
            example_id=example_id,
            question_hash=question_hash,
            outcome=outcome,
        )

    def observe(self, identity, path, confidence, parse_failed=False, truncated=False):
        return PathObservation(
            identity=identity,
            path=path,
            confidence=confidence,
            parse_failed=parse_failed,
            truncated=truncated,
        )

    def standard(self):
        """Four solves across two question clusters with mixed failures."""
        solves = [
            self.solve("MATH-500:0", "q1", 1),
            self.solve("MATH-500:1", "q1", 0),
            self.solve("MATH-500:2", "q2", 1),
            self.solve("MATH-500:3", "q2", 0),
        ]
        observations = [
            self.observe(solves[0], TRAINING, 0.8),
            self.observe(solves[0], FOLLOWUP, 0.5),
            self.observe(solves[1], TRAINING, 0.2),
            self.observe(solves[1], FOLLOWUP, 0.5),
            self.observe(solves[2], TRAINING, None, parse_failed=True),
            self.observe(solves[2], FOLLOWUP, 0.5),
            self.observe(solves[3], TRAINING, 0.5),
            self.observe(solves[3], FOLLOWUP, None, parse_failed=True, truncated=True),
        ]
        return solves, observations


class TestPairedConfidence(unittest.TestCase):
    def test_each_path_reports_calibration_counts_and_failure_totals(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()

        report = PairedConfidenceReporter().report(solves, observations)

        rows = {
            (row.request_path, row.dataset): row for row in report.path_rows
        }
        training = rows[(TRAINING, "MATH-500")]
        assert training.n == 4
        assert training.valid_calibration_n == 3
        assert training.accuracy == pytest.approx(0.5)
        assert training.brier_score == pytest.approx(0.11)
        assert training.auroc == pytest.approx(1.0)
        assert training.ece == pytest.approx(0.3)
        assert training.mean_confidence == pytest.approx(0.5)
        assert training.parse_failures == 1
        assert training.truncated_count == 0

        followup = rows[(FOLLOWUP, "MATH-500")]
        assert followup.n == 4
        assert followup.valid_calibration_n == 3
        assert followup.accuracy == pytest.approx(0.5)
        assert followup.brier_score == pytest.approx(0.25)
        assert followup.auroc == pytest.approx(0.5)
        assert followup.ece == pytest.approx(1.0 / 6.0)
        assert followup.mean_confidence == pytest.approx(0.5)
        assert followup.parse_failures == 0
        assert followup.truncated_count == 1

    def test_parse_failures_exclude_truncated_responses(self):
        examples = ExampleObservations()
        solves = [
            examples.solve("MATH-500:0", "q1", 1),
            examples.solve("MATH-500:1", "q2", 0),
        ]
        observations = [
            examples.observe(solves[0], TRAINING, None, parse_failed=True),
            examples.observe(solves[0], FOLLOWUP, None, parse_failed=True, truncated=True),
            examples.observe(solves[1], TRAINING, None, parse_failed=True, truncated=True),
            examples.observe(solves[1], FOLLOWUP, None, parse_failed=True),
        ]

        report = PairedConfidenceReporter().report(solves, observations)

        rows = {
            (row.request_path, row.dataset): row for row in report.path_rows
        }
        training = rows[(TRAINING, "MATH-500")]
        followup = rows[(FOLLOWUP, "MATH-500")]
        assert training.parse_failures == 1
        assert training.truncated_count == 1
        assert followup.parse_failures == 1
        assert followup.truncated_count == 1
        for row in (training, followup):
            assert row.parse_failures + row.truncated_count == row.n

    def test_partition_averages_keep_id_and_ood_and_never_merge_paths(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()
        ood_solve = examples.solve(
            "AIME:0", "q3", 1, dataset="AIME", domain="ood"
        )
        solves = solves + [ood_solve]
        observations = observations + [
            examples.observe(ood_solve, TRAINING, 0.7),
            examples.observe(ood_solve, FOLLOWUP, 0.9),
        ]

        report = PairedConfidenceReporter().report(solves, observations)

        averages = {
            (row.request_path, row.domain): row
            for row in report.partition_averages
        }
        assert set(averages) == {
            (TRAINING, "id"),
            (TRAINING, "ood"),
            (FOLLOWUP, "id"),
            (FOLLOWUP, "ood"),
        }
        assert averages[(TRAINING, "id")].datasets == 1
        assert averages[(TRAINING, "id")].brier_score == pytest.approx(0.11)
        assert averages[(TRAINING, "ood")].brier_score == pytest.approx(0.09)
        assert averages[(FOLLOWUP, "ood")].brier_score == pytest.approx(0.01)
        assert averages[(FOLLOWUP, "ood")].mean_confidence == pytest.approx(0.9)

    def test_paired_differences_use_stable_identity_and_keep_missing_pairs(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()
        # Drop the follow-up record for the fourth solve entirely.
        observations = [
            observation
            for observation in observations
            if not (
                observation.identity.example_id == "MATH-500:3"
                and observation.path is FOLLOWUP
            )
        ]

        report = PairedConfidenceReporter().report(solves, observations)

        by_id = {
            difference.identity.example_id: difference
            for difference in report.paired_examples
        }
        first = by_id["MATH-500:0"]
        assert first.complete
        assert first.delta_confidence == pytest.approx(-0.3)
        assert first.delta_brier == pytest.approx(0.21)
        second = by_id["MATH-500:1"]
        assert second.delta_confidence == pytest.approx(0.3)
        assert second.delta_brier == pytest.approx(0.21)
        third = by_id["MATH-500:2"]
        assert third.complete
        assert third.delta_confidence is None
        assert third.delta_brier is None
        fourth = by_id["MATH-500:3"]
        assert fourth.complete is False
        assert fourth.user_followup is None
        assert fourth.missing_paths == (FOLLOWUP,)
        assert fourth.delta_confidence is None

        assert report.pairing["total_solves"] == 4
        assert report.pairing["complete_pairs"] == 3
        assert report.pairing["missing_training_prompt"] == 0
        assert report.pairing["missing_user_followup"] == 1

    def test_question_cluster_bootstrap_reports_paired_intervals(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()
        config = BootstrapConfig(seed=0, resample_count=50, confidence_level=0.95)

        report = PairedConfidenceReporter().report(
            solves, observations, bootstrap_config=config
        )

        assert len(report.bootstraps) == 1
        bootstrap = report.bootstraps[0]
        assert bootstrap.model == MODEL
        assert bootstrap.status is PairedEvidenceStatus.COMPLETE
        assert bootstrap.reason is None
        assert bootstrap.effective_cluster_count == 2
        assert bootstrap.paired_cluster_count == 2
        assert bootstrap.effective_rollout_count == 4
        assert bootstrap.missing_training_prompt_count == 0
        assert bootstrap.missing_user_followup_count == 0
        assert bootstrap.effective_calibration_rollout_counts == {
            "training_prompt": 3,
            "user_followup": 3,
        }
        assert bootstrap.metrics["accuracy"].observed == pytest.approx(0.0)
        assert bootstrap.metrics["brier"].observed == pytest.approx(0.14)
        assert bootstrap.metrics["auroc"].observed == pytest.approx(-0.5)
        assert bootstrap.metrics["ece"].observed == pytest.approx(1.0 / 6.0 - 0.3)
        for metric in bootstrap.metrics.values():
            assert metric.defined_count + metric.undefined_count == 50
            assert metric.lower is not None
            assert metric.upper is not None
            assert metric.lower <= metric.upper
        for name in ("accuracy", "brier", "ece"):
            assert bootstrap.metrics[name].defined_count == 50
        # A resample that selects only the second cluster has one outcome class on
        # each path, so AUROC is undefined there and excluded from the interval.
        assert bootstrap.metrics["auroc"].defined_count > 0
        assert "auroc" not in bootstrap.undefined_metrics

    def test_bootstrap_is_reproducible_for_the_same_seed(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()
        config = BootstrapConfig(seed=7, resample_count=40)

        first = PairedConfidenceReporter().report(
            solves, observations, bootstrap_config=config
        )
        second = PairedConfidenceReporter().report(
            solves, observations, bootstrap_config=config
        )

        assert first.bootstraps[0].as_dict() == second.bootstraps[0].as_dict()

    def test_bootstrap_reports_insufficient_evidence_without_complete_pairs(self):
        examples = ExampleObservations()
        solves, observations = examples.standard()
        training_only = [
            observation
            for observation in observations
            if observation.path is TRAINING
        ]

        report = PairedConfidenceReporter().report(solves, training_only)

        bootstrap = report.bootstraps[0]
        assert bootstrap.status is PairedEvidenceStatus.INSUFFICIENT_EVIDENCE
        assert bootstrap.reason == "no_complete_pairs"
        assert bootstrap.effective_rollout_count == 0
        assert bootstrap.missing_user_followup_count == 4
        for metric in bootstrap.metrics.values():
            assert metric.observed is None
            assert metric.lower is None
            assert metric.upper is None
            assert metric.defined_count == 0

    def test_bootstrap_reports_insufficient_evidence_when_calibration_is_undefined(self):
        examples = ExampleObservations()
        solves = [
            examples.solve("MATH-500:0", "q1", 1),
            examples.solve("MATH-500:1", "q2", 0),
        ]
        observations = [
            examples.observe(solves[0], TRAINING, None, parse_failed=True),
            examples.observe(solves[0], FOLLOWUP, None, parse_failed=True),
            examples.observe(solves[1], TRAINING, None, parse_failed=True),
            examples.observe(solves[1], FOLLOWUP, None, parse_failed=True),
        ]

        report = PairedConfidenceReporter().report(solves, observations)

        bootstrap = report.bootstraps[0]
        assert bootstrap.status is PairedEvidenceStatus.INSUFFICIENT_EVIDENCE
        assert bootstrap.reason == "no_defined_calibration_resamples"
        for name in ("auroc", "brier", "ece"):
            assert bootstrap.metrics[name].lower is None
            assert bootstrap.metrics[name].upper is None
            assert bootstrap.metrics[name].defined_count == 0
        assert "auroc" in bootstrap.undefined_metrics
        assert "brier" in bootstrap.undefined_metrics
        assert "ece" in bootstrap.undefined_metrics

    def test_report_rejects_an_observation_without_a_saved_solve(self):
        examples = ExampleObservations()
        solves = [examples.solve("MATH-500:0", "q1", 1)]
        stranger = examples.solve("MATH-500:9", "q9", 1)
        observations = [examples.observe(stranger, TRAINING, 0.5)]

        with pytest.raises(ValueError, match="solve"):
            PairedConfidenceReporter().report(solves, observations)

    def test_report_rejects_duplicate_observations_for_one_path(self):
        examples = ExampleObservations()
        solves = [examples.solve("MATH-500:0", "q1", 1)]
        observations = [
            examples.observe(solves[0], TRAINING, 0.5),
            examples.observe(solves[0], TRAINING, 0.6),
        ]

        with pytest.raises(ValueError, match="duplicate"):
            PairedConfidenceReporter().report(solves, observations)
