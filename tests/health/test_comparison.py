"""Public inner comparison seam, without saved-artifact adapter dependencies."""


from types import SimpleNamespace
from cygnus.health.comparison import (
    HealthUpstreamComparisonAnalysis,
    RolloutLabelComparison,
    SavedConfidenceReadout,
)
import unittest


class TestHealthComparison(unittest.TestCase):
    def test_inner_comparison_preserves_rollout_identity_in_supplied_order(self):
        audits = [
            SimpleNamespace(
                question_hash=f"question-{index}",
                answer_reask_used=False,
                format_valid=True,
                confidence_final=confidence,
                outcome_train=outcome,
            )
            for index, (confidence, outcome) in enumerate(((0.2, 0), (0.8, 1)))
        ]
        pairs = [
            (
                SavedConfidenceReadout(audit, audit.confidence_final),
                RolloutLabelComparison(
                    rollout_id=f"health:{audit.question_hash.rsplit('-', 1)[1]}:0",
                    question_hash=audit.question_hash,
                    outcome_train=audit.outcome_train,
                    math_verify_outcome=1 - audit.outcome_train,
                    outcome_upstream=1 - audit.outcome_train,
                    exact_match_fallback_accepted=False,
                ),
            )
            for audit in reversed(audits)
        ]

        report = HealthUpstreamComparisonAnalysis().analyze(pairs, train_questions=[])

        assert [
            (record.rollout_id, record.outcome_train) for record in report.full.records
        ] == [
            ("health:1:0", 1),
            ("health:0:0", 0),
        ]
        assert report.full.metrics["group_imputed"]["train"].accuracy == 0.5
        assert report.full.metrics["group_imputed"]["upstream"].accuracy == 0.5
        assert report.full.label_flips.total == 2
