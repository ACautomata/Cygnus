"""Finite production witnesses for confidence and protocol relations."""

import json
import tempfile
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import pytest
from microscopium import Manifest, SpecRegistry

from cygnus.adapters.metrics import EvaluationRow, MetricAverage
from cygnus.adapters.verl_reward import RewardDiagnosticsSummary
from cygnus.audit.reward_comparison import BimodalReference, BrierReward
from cygnus.cli.proof_inventory import ProofInventory
from cygnus.evaluation.prompt_comparison import (
    PromptComparisonSummary,
    RubricPromptComparisonReporter,
)
from cygnus.reward.formula import RewardFormula
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import FormatRule
from cygnus.reward.shape import (
    BimodalCorners,
    BimodalRewardShape,
    ConfidenceGate,
    PaperRewardShape,
)

ROOT = Path(__file__).resolve().parents[1]


class TestConfidenceRelations(unittest.TestCase):
    def test_confidence_relations_cover_reviewed_inventory(self):
        registry = SpecRegistry()
        policy = json.loads((ROOT / "cygnus/cli/proof_policy.json").read_text())
        for group in policy["python"]:
            if group["owner"] != "#247":
                continue
            for target in group["targets"]:
                module, cls, method = target.rsplit(".", 2)
                registry.collect(getattr(getattr(import_module(module), cls), method))
        manifest = Manifest.build(registry.bindings)
        report = ProofInventory(ROOT).report(manifest.relations)
        assert not report["errors"]
        assert "#247" not in report["migration"]

    def test_missing_replacements_and_paper_bounds(self):
        parser = ConfidenceParser()
        assert parser.impute([]) == []
        assert parser.impute([None, None]) == [0.5, 0.5]
        assert parser.impute([0, None, 0.5]) == [0, 0.25, 0.5]
        assert parser.impute([1, None]) == [1, 1]
        paper = PaperRewardShape(0.5, RewardFormula())
        assert paper.compose(True, 1, 0.25).reward == 1.21875
        assert paper.compose(True, 0, 1).reward == 0.5
        assert paper.compose(False, 1, 1).reward == 0
        missing = "<think>x</think><answer>4</answer><analysis>x</analysis>"
        assert not FormatRule().accepts(missing, "tabc")

    def test_paper_reference_at_finite_actions(self):
        paper = BrierReward("paper")
        q = Fraction(1, 4)
        actions = (Fraction(0), q, Fraction(1))
        assert paper.reward(1, q) == Fraction(39, 32)
        assert paper.gradient(1, q) == Fraction(3, 4)
        assert paper.expected_reward(q, q) == Fraction(33, 32)
        assert paper.optimal_confidence(q, actions) == q
        with pytest.raises(ValueError):
            paper.reward(1, Fraction(-1, 4))

    def test_bimodal_default_corners_and_finite_decision(self):
        gate = ConfidenceGate()
        shape = BimodalRewardShape(BimodalCorners(), gate, RewardFormula())
        reference = BimodalReference(Fraction(1, 5))
        actions = (Fraction(0), Fraction(1, 2), Fraction(1))
        for q in actions:
            assert gate.evaluate(float(q)) == pytest.approx(float(q))
        for c, q, expected in [(1, 1, "1.5"), (1, 0, "0.7"), (0, 1, "0.05"), (0, 0, "1.3")]:
            assert reference.gate(Fraction(q)) == q
            assert reference.reward(c, Fraction(q)) == Fraction(expected)
            assert shape.compose(True, c, q).reward == float(expected)
        assert reference.expected_reward(Fraction(1, 2), Fraction(0)) == 1
        assert reference.optimal_confidence(Fraction(25, 41), actions) == 0
        assert reference.optimal_confidence(Fraction(26, 41), actions) == 1
        with pytest.raises(ValueError):
            reference.expected_reward(Fraction(2), Fraction(1))
        with pytest.raises(ValueError):
            shape.compose(True, 2, 0.5)

    def test_finite_prompt_thresholds_and_quantiles(self):
        summary = PromptComparisonSummary.length_summary
        assert summary([])["p90"] is None
        assert summary([3, 1, 2, 4])["p50"] == 2
        assert summary(list(range(11)))["p90"] == 9
        baseline = dict(n=100, valid_calibration_n=90, auroc=0.8, parse_rate=0.9, brier_score=0.2)
        for metric, boundary, regression, reason in [
            ("parse_rate", 0.8, 0.79, "parse_rate_regression_over_0_10"),
            ("brier_score", 0.25, 0.26, "brier_regression_over_0_05"),
            ("auroc", 0.7, 0.69, "auroc_regression_over_0_10"),
        ]:
            for value, reasons in [(baseline[metric], []), (boundary, []), (regression, [reason])]:
                candidate = {**baseline, metric: value}
                candidate["valid_calibration_n"] = round(candidate["parse_rate"] * 100)
                for versions in (
                    {"reflective-v1": baseline, "reflective-v2": candidate},
                    {"reflective-v1": candidate},
                ):
                    decision = RubricPromptComparisonReporter.decision({
                        "legacy-single-user-v1": baseline, **versions,
                    })
                    assert decision["status"] == ("human_review" if reasons else "retain_reflective")
                    assert decision["reasons"] == reasons

    def test_reporting_omits_missing_values_instead_of_imputing(self):
        tmp_path = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        row = dict(group_id="g", parse_status="failed", format=1, outcome=1, brier_term=0, reward=0)
        rows = [
            dict(row, segment_type=segment, confidence=value)
            for segment, value in [("solve", None), ("score", None), ("score", 0), ("score", 0.5)]
        ]
        (tmp_path / "segment-reward-diagnostics-1.jsonl").write_text(
            "\n".join(json.dumps(record) for record in rows)
        )
        report = RewardDiagnosticsSummary(tmp_path).compute()
        assert report["confidence_mean"] == 0.25
        assert report["by_segment"]["score"]["confidence_mean"] == 0.25
        assert report["by_segment"]["solve"]["confidence_mean"] is None
        assert PromptComparisonSummary.mean([]) is None
        assert PromptComparisonSummary.mean([0, 0.5]) == 0.25

    def test_audit_and_partition_relations_are_required(self):
        report = ProofInventory(ROOT).report([])
        for name in ("cygnus.audit.reward_comparison.BimodalReference.correctness_incentive",
                     "cygnus.adapters.metrics.MetricAverage.mean"):
            assert report["python"][name]["status"] == "gap"
        assert report["lean"]["Frontier.Mechanism.bimodal_correct_premium"]["status"] == "gap"

    def test_metric_average_filters_missing_brier_scores(self):
        rows = [EvaluationRow("model", dataset, 3, None, None, brier, None, None, 0, 0, 0)
                for dataset, brier in (("A", 0.0), ("B", 0.5), ("C", None))]
        assert MetricAverage.from_rows(rows).brier_score == 0.25
        assert MetricAverage.from_rows(rows[-1:]).brier_score is None

    def test_reference_gate_interior(self):
        reference = BimodalReference(Fraction(1, 5))
        with localcontext() as ctx:
            ctx.prec = 100
            low = 1 / (1 + Decimal("2.5").exp())
            high = 1 - low
            for q, exponent in ((Fraction(1, 4), "1.25"), (Fraction(3, 4), "-1.25")):
                gate = reference.gate(q)
                expected = Fraction((1 / (1 + Decimal(exponent).exp()) - low) / (high - low))
                assert 0 < gate.lower <= expected <= gate.upper < 1

    def test_reference_premium_is_reward_difference(self):
        reference = BimodalReference(Fraction(1, 5))
        for q in (Fraction(0), Fraction(1, 4), Fraction(1)):
            correct = reference.reward(1, q)
            incorrect = reference.reward(0, q)
            premium = reference.correctness_incentive(q)
            if isinstance(premium, Fraction):
                assert premium == correct - incorrect
            else:
                assert premium.lower == correct.lower - incorrect.upper
                assert premium.upper == correct.upper - incorrect.lower
