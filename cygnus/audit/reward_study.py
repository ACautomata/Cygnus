"""Application service for the T3 reward-shape comparison evidence."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from cygnus.audit.joint_policy import JointPolicyEnvironment
from cygnus.audit.model import AuditDeclarationError, EnvironmentKind
from cygnus.audit.reward_comparison import (
    BimodalReference, FrozenRewardEvaluator, JointObjectiveEvaluation,
    RealInterval, RewardCandidate, RewardCandidateCatalog,
)


class RewardComparisonReport:
    """Runs every declared candidate on identical finite outcome atoms."""

    def build(self, document: object) -> dict[str, Any]:
        declaration = document.reward_comparison
        catalog = RewardCandidateCatalog()
        candidates = [catalog.paper(), catalog.logarithmic(), catalog.spherical()]
        candidates += [catalog.brier(Fraction(w)) for w in declaration["extra_brier_weights"]]
        candidates += [catalog.bimodal(Fraction(tau)) for tau in declaration["bimodal_taus"]]
        environment = document.environment
        evaluator = FrozenRewardEvaluator()
        records = [self._candidate(candidate, environment, document.marginal_information) for candidate in candidates]
        counterexamples = self._counterexamples(candidates, document, declaration["counterexample_inputs"])
        for record in records:
            record["counterexample_results"] = counterexamples[record["candidate_id"]]
            record["decision"] = "retain_baseline" if record["candidate_id"] == "paper_code" else "eliminate"
            record["decision_reason"] = self._reason(record)
        control = self._deterministic_control(candidates, document, declaration["deterministic_control_input"])
        return {
            "schema_version": 1,
            "shared_frozen_distribution": True,
            "pairing": "same atoms, outcomes, weights and declared confidences; no resampling",
            "common_random_numbers": "paired deterministic finite outcomes; stochastic laws are enumerated exactly",
            "recommendation": "keep_paper_reward_no_replacement",
            "scope": "T3 only; T5 must decide whether to combine reward and estimator evidence",
            "candidate_count": len(records),
            "candidates": records,
            "deterministic_verifier_control": control,
            "independent_recomputation_required": True,
            "proof_references": [
                "Frontier.audit_brier_extra_weight_static_low_rate_reversal",
                "Frontier.Grid.grid_t3_brier_extra_weight_inversion",
            ],
            "preserved_properties": [
                "论文 Brier 项 fixed-F properness 与边际校准不变",
                "确定性 verifier 完整报告状态下，所有严格 proper 候选的正确率排序不变",
                "候选使用同一冻结原子；没有换样本制造有利结果",
            ],
            "abandoned_properties": [
                "strict properness 可推出跨联合策略的边际正确率排序",
                "spherical 的有界性可保证低正确率区域的正确率单调性",
                "更大 Brier 权重不改变静态联合策略排序",
                "判定型双峰可作为概率型 proper reward 的替代品",
            ],
            "unproven": [
                "有限样本训练、真实 LLM rollout 和策略更新可达性",
                "任意连续严格 proper scoring rule 的全分类",
                "本票不决定 T5 是否组合奖励与估计器",
            ],
        }

    def _candidate(self, candidate: RewardCandidate, environment: JointPolicyEnvironment, marginal: str) -> dict[str, Any]:
        evaluator = FrozenRewardEvaluator()
        conditional = evaluator.report_at_level(candidate, environment, "reporting")
        coarse = evaluator.report_at_level(candidate, environment, marginal)
        joint, accuracy = evaluator.joint_optima(candidate, environment)
        return {
            "candidate_id": candidate.candidate_id,
            "confidence_type": candidate.confidence_type,
            "proper": candidate.proper,
            "formula": self._formula(candidate),
            "conditional": self._evaluation(conditional),
            "marginal": self._evaluation(coarse),
            "joint_optimum": self._evaluation(joint),
            "accuracy_optimum": self._evaluation(accuracy),
            "joint_accuracy_inversion": joint.accuracy < accuracy.accuracy,
            "boundary_rewards": self._boundaries(candidate, gradient=False),
            "boundary_gradients": self._boundaries(candidate, gradient=True),
            "correctness_incentive": self._incentives(candidate),
            "paired_against_paper": evaluator.paired_rewards(RewardCandidateCatalog().paper(), candidate, environment),
            "low_rate_monotonicity": evaluator.low_rate_scan(RewardCandidateCatalog().paper(), candidate),
            "degenerate_policies": self._degenerate(candidate),
        }

    def _counterexamples(self, candidates: list[RewardCandidate], document: object, paths: list[str]) -> dict[str, list[dict[str, Any]]]:
        from cygnus.adapters.joint_policy import JointPolicyDocumentReader
        evaluator = FrozenRewardEvaluator()
        output = {candidate.candidate_id: [] for candidate in candidates}
        for name in paths:
            other = JointPolicyDocumentReader().read(document.source_path.parent / name).environment
            for candidate in candidates:
                optimum, accuracy = evaluator.joint_optima(candidate, other)
                output[candidate.candidate_id].append({
                    "environment_id": other.environment_id,
                    "reward_optimal_answer": optimum.solve_segment,
                    "accuracy_optimal_answer": accuracy.solve_segment,
                    "reward_optimal_accuracy": str(optimum.accuracy),
                    "accuracy_optimal_accuracy": str(accuracy.accuracy),
                    "strict_accuracy_inversion": optimum.accuracy < accuracy.accuracy,
                })
        return output

    def _deterministic_control(self, candidates: list[RewardCandidate], document: object, name: str) -> dict[str, Any]:
        from cygnus.adapters.joint_policy import JointPolicyDocumentReader
        environment = JointPolicyDocumentReader().read(document.source_path.parent / name).environment
        if environment.kind is not EnvironmentKind.DETERMINISTIC_VERIFIER:
            raise AuditDeclarationError("deterministic control has incompatible environment")
        evaluator = FrozenRewardEvaluator()
        rows = []
        for candidate in candidates:
            optimum, accuracy = evaluator.joint_optima(candidate, environment)
            rows.append({"candidate_id": candidate.candidate_id, "reward_answer": optimum.solve_segment,
                         "accuracy_answer": accuracy.solve_segment, "preserved": optimum.accuracy >= accuracy.accuracy})
        return {"environment_id": environment.environment_id, "candidates": rows,
                "accuracy_order_preserved": all(row["preserved"] for row in rows)}

    @staticmethod
    def _evaluation(value: JointObjectiveEvaluation) -> dict[str, Any]:
        return {
            "answer": value.solve_segment,
            "expected_reward": value.expected_reward.serialize(),
            "accuracy": str(value.accuracy),
            "expected_brier_risk": str(value.expected_brier_risk),
            "confidence_by_information_state": {key: str(q) for key, q in value.confidence_by_state.items()},
            "tied_answers": list(value.tied_solve_segments),
        }

    @staticmethod
    def _boundaries(candidate: RewardCandidate, gradient: bool) -> list[dict[str, str | int]]:
        rows = []
        for outcome in (0, 1):
            for q in (Fraction(0), Fraction(1)):
                value = candidate.gradient(outcome, q) if gradient else candidate.reward(outcome, q)
                if isinstance(value, Fraction):
                    value = RealInterval.exact(value)
                rows.append({"outcome": outcome, "confidence": str(q), "value": value.serialize()})
        return rows

    @staticmethod
    def _incentives(candidate: RewardCandidate) -> list[dict[str, str]]:
        rows = []
        for confidence in (Fraction(0), Fraction(1, 2), Fraction(1)):
            value = candidate.correctness_incentive(confidence)
            if isinstance(value, Fraction):
                value = RealInterval.exact(value)
            rows.append({"confidence": str(confidence), "d_reward_d_rate": value.serialize()})
        return rows

    @staticmethod
    def _degenerate(candidate: RewardCandidate) -> dict[str, Any]:
        arithmetic = candidate.expected_reward(Fraction(0), Fraction(0))
        deliberate_wrong = candidate.expected_reward(Fraction(1, 2), Fraction(1, 2))
        if isinstance(arithmetic, Fraction):
            arithmetic = RealInterval.exact(arithmetic)
        if isinstance(deliberate_wrong, Fraction):
            deliberate_wrong = RealInterval.exact(deliberate_wrong)
        return {
            "certain_wrong_honest_reward": arithmetic.serialize(),
            "half_rate_honest_reward": deliberate_wrong.serialize(),
            "certain_wrong_beats_half_rate": arithmetic.lower is not None and arithmetic.lower > deliberate_wrong.upper,
            "conditional_reward_unbounded_below": arithmetic.lower is None or deliberate_wrong.lower is None,
            "unbounded_boundary": any(
                isinstance(candidate.reward(c, q), RealInterval) and candidate.reward(c, q).lower is None
                for c in (0, 1) for q in (Fraction(0), Fraction(1))
            ),
        }

    @staticmethod
    def _formula(candidate: RewardCandidate) -> str:
        if isinstance(candidate, BimodalReference):
            return f"ADR-0007 corners, normalized logistic gate, tau={candidate.tau}"
        return candidate.__class__.__name__

    @staticmethod
    def _reason(record: dict[str, Any]) -> str:
        if record["candidate_id"] == "paper_code":
            return "保留为基线；T2 联合缺陷不由任一被测概率型候选解决。"
        reasons = []
        if not record["proper"]:
            reasons.append("判定型目标，不是概率型 proper reward")
        if record["joint_accuracy_inversion"] or any(row["strict_accuracy_inversion"] for row in record["counterexample_results"]):
            reasons.append("联合奖励最优仍可严格降低正确率")
        if any(row["strict_accuracy_reversal"] for row in record["low_rate_monotonicity"]):
            reasons.append("低正确率区域出现静态正确率倒置")
        if record["degenerate_policies"]["unbounded_boundary"]:
            reasons.append("错误端点置信度奖励无下界，端点梯度发散")
        if record["degenerate_policies"]["certain_wrong_beats_half_rate"]:
            reasons.append("确定答错优于一半正确率的诚实报告")
        if any(row["rank_change"] for row in record["paired_against_paper"]):
            reasons.append("改变冻结组内排序但未修复已确认缺陷")
        return "；".join(reasons) or "没有针对 T2 缺陷的必要改进"
