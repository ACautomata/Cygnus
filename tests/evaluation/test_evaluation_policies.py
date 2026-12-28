import unittest
from cygnus.evaluation.acceptance import MathRunAcceptance
from cygnus.evaluation.criteria import (
    CriterionResult,
    CriterionStatus,
    CriterionStatusPolicy,
)
from cygnus.evaluation.hypothesis import HypothesisVerdictPolicy


class EvaluationPoliciesScenario:
    def criterion(self, criterion_id: str, status: str) -> CriterionResult:
        return CriterionResult(
            criterion_id=criterion_id,
            title=criterion_id,
            status=CriterionStatus(status),
            evidence="evidence",
        )


scenario = EvaluationPoliciesScenario()


class TestEvaluationPolicies(unittest.TestCase):
    def test_criterion_status_policy_prefers_fail_over_incomplete_and_pass(self):
        policy = CriterionStatusPolicy()

        assert (
            policy.overall_status(
                [CriterionStatus.PASS, CriterionStatus.FAIL, CriterionStatus.INCOMPLETE],
                evaluation_complete=True,
            )
            == CriterionStatus.FAIL
        )
        assert (
            policy.overall_status(
                [CriterionStatus.PASS, CriterionStatus.INCOMPLETE],
                evaluation_complete=True,
            )
            == CriterionStatus.INCOMPLETE
        )
        assert (
            policy.overall_status(
                [CriterionStatus.PASS, CriterionStatus.PASS], evaluation_complete=False
            )
            == CriterionStatus.INCOMPLETE
        )
        assert (
            policy.overall_status(
                [CriterionStatus.PASS, CriterionStatus.PASS], evaluation_complete=True
            )
            == CriterionStatus.PASS
        )

    def test_criterion_status_renders_as_its_value_on_supported_python_versions(self):
        assert str(CriterionStatus.PASS) == "PASS"
        assert str(CriterionStatus.INCOMPLETE) == "INCOMPLETE"
        assert "{}".format(CriterionStatus.FAIL) == "FAIL"
        assert CriterionStatus("REPORT") is CriterionStatus.REPORT

    def test_criterion_result_round_trips_the_shared_status_value(self):
        result = CriterionResult.from_dict(
            {
                "criterion_id": "training",
                "title": "训练不崩",
                "status": "PASS",
                "evidence": "ok",
            },
            "report.json",
        )

        assert result.status is CriterionStatus.PASS
        assert result.as_dict() == {
            "criterion_id": "training",
            "title": "训练不崩",
            "status": "PASS",
            "evidence": "ok",
        }

    def test_hypothesis_policy_uses_metric_direction_including_accuracy(self):
        policy = HypothesisVerdictPolicy()
        rubric = {
            "id": {"auroc": 0.7, "brier_score": 0.2, "accuracy": 0.6},
            "ood": {"auroc": 0.6, "brier_score": 0.3, "accuracy": 0.5},
        }
        upstream = {
            "id": {"auroc": 0.65, "brier_score": 0.25, "accuracy": 0.55},
            "ood": {"auroc": 0.6, "brier_score": 0.3, "accuracy": 0.5},
        }

        evidence = policy.calibration_evidence(rubric, upstream)
        verdict, reasons = policy.verdict(
            [scenario.criterion("training", "PASS"), scenario.criterion("auroc", "PASS"), scenario.criterion("parse", "PASS")],
            True,
            evidence,
        )

        assert evidence["id"]["accuracy"]["beats_upstream_rlcr"] is True
        assert evidence["id"]["brier_score"]["beats_upstream_rlcr"] is True
        assert evidence["id"]["auroc"]["beats_upstream_rlcr"] is True
        assert evidence["ood"]["auroc"]["beats_upstream_rlcr"] is False
        assert evidence["ood"]["auroc"]["worse_than_upstream_rlcr"] is False
        assert verdict == "SUPPORTED"
        assert any("accuracy" in reason for reason in reasons)

    def test_hypothesis_policy_keeps_fail_priority_over_missing_data(self):
        policy = HypothesisVerdictPolicy()
        evidence = policy.calibration_evidence(
            {
                "id": {"auroc": None, "brier_score": None, "accuracy": None},
                "ood": {"auroc": 0.5, "brier_score": 0.5, "accuracy": 0.5},
            },
            {
                "id": {"auroc": 0.5, "brier_score": 0.5, "accuracy": 0.5},
                "ood": {"auroc": 0.5, "brier_score": 0.5, "accuracy": 0.5},
            },
        )

        verdict, reasons = policy.verdict(
            [scenario.criterion("training", "PASS"), scenario.criterion("auroc", "FAIL"), scenario.criterion("parse", "INCOMPLETE")],
            False,
            evidence,
        )

        assert verdict == "REFUTED"
        assert "auroc" in reasons[0]

    def test_math_run_acceptance_rejects_a_non_complete_recipe(self):
        acceptance = MathRunAcceptance()
        environment = {
            **MathRunAcceptance.EXPECTED_ENVIRONMENT,
            "EXPERIMENT_MODE": "smoke",
        }

        criteria = acceptance.evaluate(environment, [], [], {}, None)

        assert [item.status for item in criteria] == [
            CriterionStatus.INCOMPLETE,
            CriterionStatus.INCOMPLETE,
            CriterionStatus.INCOMPLETE,
        ]
        assert "完整配方不匹配" in criteria[0].evidence
