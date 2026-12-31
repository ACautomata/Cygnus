"""End-to-end CLI tests for the T5 exact finite-policy optimisation study.

Expected values for the worked two-action example are derived by hand below
(independent of the cygnus implementation), and the checked-in examples cover
saturation, low-confidence degeneracy, accuracy loss, zero gradient and
within-group ties.
"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from tests.recompute_dependencies import RecomputeDependencyAudit
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RECOMPUTE = ROOT / "proofs" / "verifiers" / "recompute_policy_optimization.py"


class PolicyOptimizationCliScenario:
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "audit", "information", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def write_json(self, path: Path, payload: dict[str, object]) -> Path:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def worked_declaration(self) -> dict[str, object]:
        """Two-action worked example: correct_high (y1, q=1) and wrong_low (y0, q=0).

        Deterministic verifier y1->1, y0->0, so paper reward of a rollout is
        3/2 on correct_high and 1 on wrong_low.  Initial weights (1/2, 1/2),
        K=2, one step with eta=1/2.  Exact target at the initial policy is
        G=(1/8, -1/8); the original self-inclusive estimator scales it by
        (K-1)/K=1/2 (expectation (1/16, -1/16), bias L2^2 = 1/128), whereas LOO
        is unbiased.  Variance traces: self-inclusive 1/128, LOO 1/32.
        """
        return {
            "schema_version": 1,
            "witness_id": "t5-worked-policy",
            "information_state": {
                "id": "F_solve",
                "sigma_algebra": "sigma(solve_segment)",
                "contains": ["solve_segment"],
                "excludes": ["latent_correctness"],
            },
            "environment": {
                "kind": "deterministic_verifier",
                "latent_correctness_symbol": "c_det(F_solve)",
                "verifier": {
                    "kind": "deterministic_exact_match",
                    "mapping": {"y1": 1, "y0": 0},
                },
            },
            "joint_distribution": [
                {
                    "solve_segment": "y1",
                    "confidence": {"kind": "deterministic_scoring", "value": "1"},
                    "weight": "1/2",
                },
                {
                    "solve_segment": "y0",
                    "confidence": {"kind": "deterministic_scoring", "value": "0"},
                    "weight": "1/2",
                },
            ],
            "reward": {"kind": "paper_code", "format_valid": True},
            "claims": [],
            "policy_optimization": {
                "study_id": "t5-worked-policy",
                "group_size": 2,
                "steps": 1,
                "step_size": "1/2",
                "thresholds": {"low_confidence_max": "1/10", "saturation_min": "9/10"},
                "monte_carlo": {"seed": 5, "groups_per_step": 2},
                "actions": [
                    {
                        "action_id": "correct_high",
                        "solve_segment": "y1",
                        "confidence_law": [{"value": "1", "weight": "1"}],
                    },
                    {
                        "action_id": "wrong_low",
                        "solve_segment": "y0",
                        "confidence_law": [{"value": "0", "weight": "1"}],
                    },
                ],
                "initial_weights": {"correct_high": "1/2", "wrong_low": "1/2"},
                "arms": [
                    {
                        "arm_id": "original",
                        "reward": {"kind": "paper_code"},
                        "baseline": "self_inclusive",
                        "confidence_mode": "sampled",
                    },
                    {
                        "arm_id": "loo",
                        "reward": {"kind": "paper_code"},
                        "baseline": "leave_one_out",
                        "confidence_mode": "sampled",
                    },
                ],
            },
        }

    def arms_by_id(self, report: dict[str, object]) -> dict[str, dict[str, object]]:
        return {arm["arm"]["arm_id"]: arm for arm in report["policy_optimization"]["arms"]}


scenario = PolicyOptimizationCliScenario()


class TestPolicyOptimizationCli(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_cli_exact_trace_static_vs_iterative_and_common_random_numbers(self):
        tmp_path = self._make_tmp_path()
        claim_path = scenario.write_json(tmp_path / "worked.json", scenario.worked_declaration())
        output_path = tmp_path / "report.json"

        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["policy_optimization"]
        assert study["study"]["monte_carlo"] == {
            "coupling": (
                "same seed and per-position uniform draw order across arms; "
                "not a guarantee of identical action trajectories after policy updates"
            ),
            "groups_per_step": 2,
            "seed": 5,
        }
        assert study["initial_policy"] == {"correct_high": "1/2", "wrong_low": "1/2"}
        arms = scenario.arms_by_id(report)

        original = arms["original"]
        assert original["arm"]["is_original_rlcr"] is True
        loo = arms["loo"]
        assert loo["arm"]["is_original_rlcr"] is False

        # Static optimum is the exact best vertex of L(pi) = sum pi*r, not a claim
        # about where the iterative trajectory lands.
        static = original["static_optimum"]
        assert Fraction(static["max_expected_reward"]) == Fraction(3, 2)
        assert [a["action_id"] for a in static["reward_optimal_actions"]] == ["correct_high"]
        assert static["chosen_action"] == "correct_high"
        assert Fraction(static["accuracy_optimal_max"]) == 1
        assert Fraction(static["metrics"]["expected_objective"]) == Fraction(3, 2)

        for arm_id, expected_gradient, expected_bias_l2, expected_variance, terminal_objective, terminal_gap in (
            (
                "original",
                {"correct_high": Fraction(1, 16), "wrong_low": Fraction(-1, 16)},
                Fraction(1, 128),
                Fraction(1, 128),
                Fraction(161, 128),
                Fraction(31, 128),
            ),
            (
                "loo",
                {"correct_high": Fraction(1, 8), "wrong_low": Fraction(-1, 8)},
                Fraction(0),
                Fraction(1, 32),
                Fraction(81, 64),
                Fraction(15, 64),
            ),
        ):
            trace = arms[arm_id]["exact_reference"]["trace"]
            assert len(trace) == 2
            step0 = trace[0]
            step1 = trace[1]
            assert step0["step"] == 0 and step1["step"] == 1
            assert step0["metrics"]["expected_objective"] == "5/4"
            assert step0["gradient_target"] == {"correct_high": "1/8", "wrong_low": "-1/8"}
            assert {k: Fraction(v) for k, v in step0["gradient_expected"].items()} == expected_gradient
            assert Fraction(step0["gradient_bias_l2_squared"]) == expected_bias_l2
            assert Fraction(step0["gradient_variance_trace"]) == expected_variance
            assert step0["enumerated_groups"] == 4
            assert step0["rollout_leaves"] == 2
            # Deterministic rewards: only between-action groups differ, probability 1/2.
            assert Fraction(step0["group_ties"]["all_equal_reward_probability"]) == Fraction(1, 2)
            assert step0["flags"]["within_group_all_equal_reward"] is False
            assert step0["flags"]["zero_expected_gradient"] is False
            assert step1["weights"] == step0["next_weights"]
            assert step1["next_weights"] is None
            assert Fraction(step1["metrics"]["expected_objective"]) == terminal_objective
            assert Fraction(step1["static_reward_gap"]) == terminal_gap
            analysis = arms[arm_id]["exact_reference"]["analysis"]
            assert Fraction(analysis["terminal_objective"]) == terminal_objective
            assert Fraction(analysis["terminal_static_reward_gap"]) == terminal_gap
            assert Fraction(analysis["terminal_accuracy"]) == (
                Fraction(33, 64) if arm_id == "original" else Fraction(17, 32)
            )
            assert analysis["first_degeneration"] is None
            assert analysis["first_signal_loss"] is None
            assert analysis["reached_static_reward_optimum"] is False
            assert analysis["terminal_is_static_optimum_vertex"] is False

        # Exactly computed terminal weights: original (33/64, 31/64), LOO (17/32, 15/32).
        assert loo["exact_reference"]["analysis"]["terminal_weights"] == {
            "correct_high": "17/32",
            "wrong_low": "15/32",
        }
        assert original["exact_reference"]["analysis"]["terminal_weights"] == {
            "correct_high": "33/64",
            "wrong_low": "31/64",
        }

        # Monte Carlo path: shared seed and per-step budget, all groups recorded.
        for arm in (original, loo):
            mc = arm["monte_carlo"]
            assert mc["budget"] == {
                "coupling": (
                    "same seed and per-position uniform draw order across arms; "
                    "not a guarantee of identical action trajectories after policy updates"
                ),
                "groups_per_step": 2,
                "seed": 5,
            }
            assert len(mc["trace"]) == 2
            step0 = mc["trace"][0]
            assert step0["metrics"]["expected_objective"] == "5/4"
            assert step0["group_ties"]["total_groups"] == 2
            assert len(step0["groups"]) == 2
            for group in step0["groups"]:
                assert len(group["actions"]) == 2
                assert len(group["outcomes"]) == 2
                assert len(group["rewards"]) == 2
                assert len(group["drawn_confidences"]) == 2

        # Exact trajectories can be recomputed independently without cygnus.
        recompute = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(claim_path), "--report", str(output_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert recompute.returncode == 0, recompute.stdout + recompute.stderr
        checked = json.loads(recompute.stdout)
        assert checked["status"] == "match"
        assert checked["mismatches"] == []
        assert checked["checked_arms"] == 2
        assert checked["checked_exact_steps"] == 4
        assert checked["checked_monte_carlo_steps"] == 4
        assert checked["checked_static_optima"] == 2
        assert RecomputeDependencyAudit(ROOT).project_dependencies(RECOMPUTE) == ()

        # The unbiased LOO arm beats the original arm at the same budget.
        recommendation = study["recommendation"]
        assert recommendation["choice"] == "candidate_estimator"
        assert recommendation["preferred_arm"] == "loo"
        assert recommendation["original_arm"] == "original"
        assert "loo" in recommendation["rationale"]
        assert study["formalization"]["lean_module"] == "proofs/Frontier/Audit/PolicyOptimization.lean"
        assert len(study["formalization"]["not_formalized"]) == 2
        assert study["formalization"]["proved"]

        assert "T5 选择" in result.stdout
        assert "T5 依据" in result.stdout
        assert "静态最优" in result.stdout

    def test_checked_in_main_example_observes_saturation_estimators_and_reward_failures(self):
        tmp_path = self._make_tmp_path()
        input_path = ROOT / "examples/audit/policy-optimization-main.json"
        output_path = tmp_path / "main.report.json"

        result = scenario.run_cli("--input", str(input_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["policy_optimization"]
        arms = scenario.arms_by_id(report)
        assert len(arms) == 18
        assert study["study"]["group_size"] == 2
        assert study["study"]["steps"] == 3
        assert study["study"]["monte_carlo"]["seed"] == 7
        assert study["study"]["monte_carlo"]["groups_per_step"] == 4

        # Static optimum for the paper reward is the verifier-correct high-confidence
        # action; no arm reaches it iteratively within the three-step budget.
        for arm_id, arm in arms.items():
            static = arm["static_optimum"]
            # At correct_high (c=1, q=1) the paper reward is 3/2; both Brier
            # extra-weight variants also give 1 + 1/2 = 3/2 there, above wrong_zero.
            assert static["chosen_action"] == "correct_high"
            assert Fraction(static["max_expected_reward"]) == Fraction(3, 2)
            assert [a["action_id"] for a in static["reward_optimal_actions"]] == ["correct_high"]
            assert Fraction(static["accuracy_optimal_max"]) == 1
            exact = arm["exact_reference"]["analysis"]
            assert exact["reached_static_reward_optimum"] is False
            assert exact["terminal_is_static_optimum_vertex"] is False

        original = arms["paper_self_inclusive_sampled"]["exact_reference"]["analysis"]
        loo_sampled = arms["paper_leave_one_out_sampled"]["exact_reference"]["analysis"]
        loo_exact = arms["paper_leave_one_out_exact_expectation"]["exact_reference"]["analysis"]
        loo_exact_exact = arms["paper_leave_one_out_exact_expectation"]["exact_reference"]
        # Original estimator: biased, terminal accuracy below 1, no degeneration.
        assert original["terminal_gradient_bias_l2_squared"] != "0"
        assert Fraction(original["terminal_accuracy"]) < 1
        assert original["first_degeneration"] is None
        assert original["first_signal_loss"] is None
        # LOO removes bias but has larger gradient variance than self-inclusive at
        # the same confidence mode; iterative terminal objective and accuracy gain.
        assert loo_sampled["terminal_gradient_bias_l2_squared"] == "0"
        assert Fraction(loo_sampled["terminal_accuracy"]) == 1
        assert Fraction(loo_sampled["terminal_objective"]) > Fraction(original["terminal_objective"])
        assert Fraction(loo_sampled["initial_gradient_variance_trace"]) > Fraction(
            arms["paper_self_inclusive_sampled"]["exact_reference"]["analysis"][
                "initial_gradient_variance_trace"
            ]
        )
        # Exact confidence expectation: Rao–Blackwell conditional variance is strictly
        # positive and the higher-confidence trajectory saturates without blocking.
        conditional = loo_exact_exact["trace"][0]["confidence_conditional_variance"]
        assert Fraction(conditional["conditional_variance_share"]) == Fraction(1, 39)
        assert Fraction(conditional["exact_variance_trace"]) == Fraction(19, 576)
        assert Fraction(conditional["sampled_variance_trace"]) == Fraction(13, 384)
        assert Fraction(conditional["conditional_variance_trace"]) == Fraction(1, 1152)
        assert Fraction(conditional["sampled_variance_trace"]) == Fraction(
            conditional["exact_variance_trace"]
        ) + Fraction(conditional["conditional_variance_trace"])
        assert loo_exact["first_degeneration"] == {"kinds": ["confidence_saturated"], "step": 2}
        assert loo_exact["first_signal_loss"] is None
        assert Fraction(loo_exact["terminal_accuracy"]) == 1

        # scale_compensated loses all expected signal at step 0 for K=2 (factor 0).
        for mode in ("sampled", "exact_expectation"):
            scaled = arms[f"paper_scale_compensated_{mode}"]["exact_reference"]["analysis"]
            assert scaled["first_signal_loss"]["step"] == 0
            assert all(Fraction(v) == 0 for v in scaled["first_signal_loss"]["gradient_expected"].values())
            assert all(Fraction(v) == 0 for v in scaled["terminal_gradient_expected"].values())
            assert Fraction(scaled["terminal_accuracy"]) == Fraction(2, 3)

        # Extra Brier weight arms degrade accuracy on the original estimator and are
        # recorded as adverse evidence (negative results retained in the report).
        recommendation = study["recommendation"]
        assert recommendation["choice"] == "candidate_estimator"
        assert recommendation["preferred_arm"] == "paper_leave_one_out_exact_expectation"
        assert recommendation["preferred_arm_changed_components"] == [
            "baseline",
            "confidence_mode",
        ]
        assert recommendation["preferred_arm_is_bundled"] is True
        assert recommendation["single_component_estimator_arms"] == [
            "paper_self_inclusive_exact_expectation",
            "paper_scale_compensated_sampled",
            "paper_leave_one_out_sampled",
        ]
        assert recommendation["preferred_arm"] in recommendation["bundled_change_note"]
        assert "捆绑" in recommendation["bundled_change_note"]
        assert "单组件" in recommendation["bundled_change_note"]
        assert "统一排名规则" in recommendation["bundled_change_note"]
        assert "初始梯度方差" in recommendation["bundled_change_note"]
        assert recommendation["reward_benefit_arms"] == []
        assert "brier1_self_inclusive_sampled" in recommendation["adverse_reward_arms"]
        assert "brier1_self_inclusive_exact_expectation" in recommendation["adverse_reward_arms"]
        assert "brier_1_5_self_inclusive_sampled" in recommendation["adverse_reward_arms"]
        assert "首选 paper_leave_one_out_exact_expectation" in recommendation["rationale"]
        assert "偏差" in recommendation["rationale"]
        # The human report states both the T5 choice and the failed reward arms.
        assert "T5 选择:" in result.stdout
        assert "T5 依据:" in result.stdout
        assert "brier" in result.stdout
        assert "T5 未形式化边界" in result.stdout
        assert "真实 LLM" in result.stdout

        # Report metadata records what is formalised and what is not.
        formalization = study["formalization"]
        assert set(formalization["proved"]) == {
            "policy_sum_target_eq_zero",
            "policy_update_sum_one",
            "policy_update_nonnegative",
            "policy_update_objective_gain",
            "policy_update_gain_of_unclipped",
            "policy_update_gain_nonnegative",
            "policy_update_gain_strict_of_target_ne_zero",
            "policy_target_zero_of_constant_reward",
            "policy_update_stationary_of_zero_gradient",
        }
        assert formalization["reused_lemmas"]
        assert any("独立复算" in item for item in formalization["not_formalized"])
        assert any("不能" in item or "未" in item for item in formalization["not_formalized"])
        assert any("不能外推" in limitation or "真实 LLM" in limitation for limitation in report["limitations"])

    def test_low_confidence_example_reports_degenerate_solutions_and_accuracy_loss(self):
        tmp_path = self._make_tmp_path()
        input_path = ROOT / "examples/audit/policy-optimization-low-confidence.json"
        output_path = tmp_path / "low.report.json"

        result = scenario.run_cli("--input", str(input_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["policy_optimization"]
        arms = scenario.arms_by_id(report)
        assert len(arms) == 8

        # The original estimator remains a low-confidence degenerate policy throughout.
        original = arms["paper_self_inclusive_sampled"]["exact_reference"]["analysis"]
        assert original["first_degeneration"] == {"kinds": ["low_confidence_degenerate"], "step": 0}
        assert Fraction(original["terminal_accuracy"]) < Fraction(1, 2)
        assert Fraction(original["terminal_metrics"]["expected_confidence"]) <= Fraction(1, 10)

        # With paper reward the static optimum is the correct low-confidence action,
        # whereas the Brier extra-weight reward statically prefers wrong_zero.
        assert arms["paper_self_inclusive_sampled"]["static_optimum"]["chosen_action"] == "correct_low"
        assert arms["paper_self_inclusive_sampled"]["static_optimum"]["accuracy_optimal_max"] == "1"
        for arm_id, arm in arms.items():
            if arm_id.startswith("brier1_"):
                static = arm["static_optimum"]
                assert static["chosen_action"] == "wrong_zero"
                assert static["reward_optimal_actions"][0]["accuracy"] == "0"
                assert static["accuracy_optimal_max"] == "1"
                flags0 = arm["exact_reference"]["trace"][0]["flags"]
                assert flags0["low_confidence_degenerate"] is True

        # Brier extra weight drops accuracy below the initial 1/2 for the LOO arm.
        brier_loo = arms["brier1_leave_one_out_sampled"]["exact_reference"]
        assert Fraction(brier_loo["analysis"]["terminal_accuracy"]) < Fraction(1, 2)
        dropped = [
            step for step in brier_loo["trace"] if step["flags"]["accuracy_dropped"]
        ]
        assert dropped, "expected an accuracy_dropped flag on the brier LOO trajectory"

        recommendation = study["recommendation"]
        assert recommendation["choice"] == "candidate_estimator"
        assert recommendation["preferred_arm"] == "paper_leave_one_out_exact_expectation"
        assert set(recommendation["adverse_reward_arms"]) == {
            "brier1_self_inclusive_sampled",
            "brier1_self_inclusive_exact_expectation",
            "brier1_leave_one_out_sampled",
            "brier1_leave_one_out_exact_expectation",
        }
        assert recommendation["reward_benefit_arms"] == []
        assert "低置信" in recommendation["rationale"] or "退化" in recommendation["rationale"]

        # Independent recomputation agrees on every arm and step.
        recompute = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(input_path), "--report", str(output_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert recompute.returncode == 0, recompute.stdout + recompute.stderr
        assert json.loads(recompute.stdout)["status"] == "match"

    def test_zero_gradient_example_reports_ties_static_gap_and_insufficient_evidence(self):
        tmp_path = self._make_tmp_path()
        input_path = ROOT / "examples/audit/policy-optimization-zero-gradient.json"
        output_path = tmp_path / "zero.report.json"

        result = scenario.run_cli("--input", str(input_path), "--output", str(output_path))

        assert result.returncode == 0, result.stderr
        report = json.loads(output_path.read_text(encoding="utf-8"))
        study = report["policy_optimization"]
        arms = scenario.arms_by_id(report)

        for arm_id, arm in arms.items():
            trace = arm["exact_reference"]["trace"]
            step0 = trace[0]
            assert step0["gradient_target"] == {"correct_zero": "0", "wrong_zero": "0"}
            assert step0["gradient_expected"] == {"correct_zero": "0", "wrong_zero": "0"}
            assert step0["flags"]["zero_expected_gradient"] is True
            assert step0["flags"]["low_confidence_degenerate"] is True
            # Constant reward 1 for every rollout: reward ties are certain.
            assert step0["group_ties"]["all_equal_reward_probability"] == "1"
            assert step0["flags"]["within_group_all_equal_reward"] is True
            assert step0["flags"]["within_group_any_equal_reward"] is True
            if arm["arm"]["confidence_mode"] == "sampled":
                assert step0["flags"]["within_group_confidence_tie"] is True
            else:
                # Exact confidence expectation does not sample a confidence value.
                assert step0["flags"]["within_group_confidence_tie"] is False
            analysis = arm["exact_reference"]["analysis"]
            assert analysis["first_signal_loss"]["step"] == 0
            assert analysis["terminal_weights"] == {"correct_zero": "1/2", "wrong_zero": "1/2"}
            assert analysis["degeneration_or_signal_steps_by_kind"]["zero_expected_gradient"] == [0, 1, 2, 3]
            # Static reward optimum ties both actions at 1, but verifier accuracy
            # optimum is unique: the trajectory stays at accuracy 1/2.
            static = arm["static_optimum"]
            assert Fraction(static["max_expected_reward"]) == 1
            assert sorted(a["action_id"] for a in static["reward_optimal_actions"]) == [
                "correct_zero", "wrong_zero",
            ]
            assert Fraction(static["accuracy_optimal_max"]) == 1
            assert Fraction(analysis["terminal_accuracy"]) == Fraction(1, 2)
            assert analysis["reached_static_reward_optimum"] is True
            assert analysis["terminal_is_static_optimum_vertex"] is False

        recommendation = study["recommendation"]
        assert recommendation["choice"] == "insufficient_evidence"
        assert recommendation["preferred_arm"] is None
        assert recommendation["estimator_benefit_arms"] == []
        assert recommendation["reward_benefit_arms"] == []
        assert "零" in recommendation["rationale"]

        mc_step0 = arms["paper_self_inclusive_sampled"]["monte_carlo"]["trace"][0]
        assert mc_step0["group_ties"] == {
            "all_equal_reward_groups": 4,
            "any_equal_reward_groups": 4,
            "confidence_tie_groups": 4,
            "total_groups": 4,
        }
        assert mc_step0["flags"]["sampled_gradient_zero"] is True

        recompute = subprocess.run(
            [sys.executable, str(RECOMPUTE), "--input", str(input_path), "--report", str(output_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert recompute.returncode == 0, recompute.stdout + recompute.stderr
        checked = json.loads(recompute.stdout)
        assert checked["status"] == "match"
        assert checked["recommendation"] == {
            "choice": "insufficient_evidence",
            "preferred_arm": None,
        }

    def test_cli_rejects_inconsistent_policy_optimization_declarations(self):
        tmp_path = self._make_tmp_path()
        claim = scenario.worked_declaration()
        claim["policy_optimization"]["initial_weights"] = {"correct_high": "1/2"}
        claim_path = scenario.write_json(tmp_path / "bad-weights.json", claim)
        output_path = tmp_path / "bad-weights-report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(output_path))
        assert result.returncode == 2
        assert "initial_weights" in result.stderr
        assert not output_path.exists()

        claim = scenario.worked_declaration()
        claim["policy_optimization"]["arms"][0]["reward"] = {"kind": "brier_extra"}
        claim_path = scenario.write_json(tmp_path / "bad-reward.json", claim)
        bad_output = tmp_path / "bad-reward-report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(bad_output))
        assert result.returncode == 2
        assert "extra_weight" in result.stderr
        assert not bad_output.exists()

        claim = scenario.worked_declaration()
        claim["policy_optimization"]["step_size"] = "not-a-fraction"
        claim_path = scenario.write_json(tmp_path / "bad-step.json", claim)
        bad_output = tmp_path / "bad-step-report.json"
        result = scenario.run_cli("--input", str(claim_path), "--output", str(bad_output))
        assert result.returncode == 2
        assert "step_size" in result.stderr
        assert not bad_output.exists()
