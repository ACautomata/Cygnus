"""Explicit JSON input and evidence serialization for the joint-policy audit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.information_audit import SoftwareVersionReader
from cygnus.audit.exact import exact_rational
from cygnus.audit.joint_policy import (
    JointPolicyEnvironment,
    JointPolicyEvaluator,
    PolicyEvaluation,
    TrajectoryAtom,
)
from cygnus.audit.model import AuditDeclarationError, EnvironmentKind
from cygnus.audit.reward_study import (
    CandidateExtension,
    CounterexampleEnvironment,
    RewardComparisonDeclaration,
    RewardComparisonInput,
    RewardComparisonReport,
)


@dataclass(frozen=True)
class JointPolicyDocument:
    environment: JointPolicyEnvironment
    marginal_information: str
    raw_bytes: bytes
    reward_comparison: RewardComparisonInput | None = None


class JointPolicyDocumentReader:
    """Adapter from an explicit finite law to the domain environment."""

    def read(self, path: Path) -> JointPolicyDocument:
        raw = path.read_bytes()
        payload = self._payload(raw)
        environment, marginal = self._environment(payload)
        reward_input = self._reward_comparison(payload, path.parent, environment, marginal)
        return JointPolicyDocument(environment, marginal, raw, reward_input)

    def read_environment(self, path: Path) -> JointPolicyEnvironment:
        return self._environment(self._payload(path.read_bytes()))[0]

    @staticmethod
    def _payload(raw: bytes) -> dict[str, Any]:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditDeclarationError(f"invalid JSON input: {exc}") from exc
        if not isinstance(payload, dict):
            raise AuditDeclarationError("top-level declaration must be a JSON object")
        if payload.get("schema_version") != 1:
            raise AuditDeclarationError("schema_version must be 1")
        if "p" in payload or "p" in payload.get("environment", {}):
            raise AuditDeclarationError("unqualified cross-layer p is forbidden; use outcome or conditional_rate")
        return payload

    def _environment(
        self, payload: dict[str, Any]
    ) -> tuple[JointPolicyEnvironment, str]:
        env = payload["environment"]
        kind = EnvironmentKind(env["kind"])
        states = payload["information_states"]
        rows = tuple(
            TrajectoryAtom(
                atom_id=item["atom_id"],
                prompt_id=item["prompt"],
                solve_segment=item["solve_segment"],
                confidence=exact_rational.parse(item.get("confidence", "0"), "confidence"),
                weight=exact_rational.parse(item["weight"], "weight"),
                outcome=item.get("outcome"),
                conditional_rate=(
                    exact_rational.parse(item["conditional_rate"], "conditional_rate")
                    if "conditional_rate" in item
                    else None
                ),
                reporting_state=item.get("analysis", ""),
            )
            for item in payload["joint_distribution"]
        )
        environment = JointPolicyEnvironment(
            environment_id=payload["environment_id"],
            kind=kind,
            pre_answer_information=states["pre_answer"],
            reporting_information=states["reporting"],
            trajectories=rows,
            reporting_actions=tuple(
                exact_rational.parse(q, "reporting_actions")
                for q in payload["reporting_actions"]
            ),
            candidate_answers=tuple(payload.get("candidate_answers", ())),
            deterministic_joint_policies=(
                payload.get("policy_space") == "deterministic_complete_joint_policies"
            ),
        )
        return environment, payload["marginal_information"]

    def _reward_comparison(
        self,
        payload: dict[str, Any],
        base_dir: Path,
        environment: JointPolicyEnvironment,
        marginal: str,
    ) -> RewardComparisonInput | None:
        raw = payload.get("reward_comparison")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise AuditDeclarationError("reward_comparison must be an object")
        weights = self._string_list(raw.get("extra_brier_weights", []), "extra_brier_weights")
        taus = self._string_list(raw.get("bimodal_taus", []), "bimodal_taus")
        counterexample_names = self._string_list(
            raw.get("counterexample_inputs", []), "counterexample_inputs"
        )
        control_name = raw.get("deterministic_control_input")
        if not isinstance(control_name, str) or not control_name:
            raise AuditDeclarationError(
                "reward_comparison.deterministic_control_input must be a non-empty string"
            )
        control_environment = self.read_environment(base_dir / control_name)
        counterexamples = tuple(
            CounterexampleEnvironment(name, self.read_environment(base_dir / name))
            for name in counterexample_names
        )
        extensions: list[CandidateExtension] = []
        extra_raw = raw.get("extra_candidates", [])
        if not isinstance(extra_raw, list):
            raise AuditDeclarationError("reward_comparison.extra_candidates must be a list")
        for index, item in enumerate(extra_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(
                    f"reward_comparison.extra_candidates[{index}] must be an object"
                )
            kind = item.get("kind")
            if not isinstance(kind, str):
                raise AuditDeclarationError(
                    f"reward_comparison.extra_candidates[{index}].kind must be a string"
                )
            if kind == "brier_extra":
                parameter = item.get("weight")
            elif kind == "bimodal":
                parameter = item.get("tau")
            elif kind in ("logarithmic", "spherical"):
                parameter = None
            else:
                raise AuditDeclarationError(
                    f"reward_comparison.extra_candidates[{index}].kind is unsupported"
                )
            extensions.append(CandidateExtension(kind=kind, parameter=parameter))
        excludes = self._string_list(
            raw.get("exclude_candidates", []), "exclude_candidates"
        )
        declaration = RewardComparisonDeclaration(
            extra_brier_weights=weights,
            bimodal_taus=taus,
            counterexample_environments=counterexamples,
            deterministic_control_environment=control_environment,
            deterministic_control_name=control_name,
            exclude_candidates=excludes,
            extra_candidates=tuple(extensions),
        )
        return RewardComparisonInput(environment, marginal, declaration)

    @staticmethod
    def _string_list(raw: object, field: str) -> tuple[str, ...]:
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
            raise AuditDeclarationError(
                f"reward_comparison.{field} must be a list of exact rational or file strings"
            )
        return tuple(raw)


class JointPolicyReport:
    """Builds the machine-readable evidence without a final T3 recommendation."""

    def build(self, document: JointPolicyDocument, include_rewards: bool = False) -> dict[str, Any]:
        evaluator = JointPolicyEvaluator()
        environment = document.environment
        document.environment.validate_bayes_grid(document.marginal_information)
        reporting = evaluator.evaluate(environment, "reporting")
        reporting.optimal_confidence_by_group.update(
            self._reporting_confidences(environment, reporting)
        )
        marginal = evaluator.evaluate(environment, document.marginal_information)
        reporting_gap = reporting.expected_reward - marginal.expected_reward
        inversion = self._accuracy_inversion(evaluator, environment)
        counterexample = reporting_gap > 0 or (
            inversion is not None and inversion["status"] == "explicit_counterexample"
        )
        bridge_three = "unresolved"
        if environment.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            bridge_three = "proved"
        elif inversion is not None and inversion["status"] == "explicit_counterexample":
            bridge_three = "explicit_counterexample"
        report = {
            "schema_version": 1,
            "status": "refuted" if counterexample else "ok",
            "environment_id": environment.environment_id,
            "input_sha256": hashlib.sha256(document.raw_bytes).hexdigest(),
            "software": SoftwareVersionReader().read(Path(__file__).resolve().parents[2]).as_dict(),
            "proof_references": [
                "Frontier.audit_paper_reward_cond_decomp (T1 conditional reward identity)",
                "Frontier.Mechanism.expectedReward_sub_self (existing Bayes act)",
                "Frontier.audit_joint_bayes_second_moment_eq_variance_add_accuracy_sq",
                "Frontier.audit_joint_bayes_gap_eq_variance_sub_marginal_bernoulli_variance",
                "Frontier.audit_deterministic_bayes_value_eq_accuracy",
                "Frontier.audit_deterministic_joint_optimum_preserves_accuracy",
                "Frontier.Grid.grid_t2_stochastic_accuracy_inversion",
                "Frontier.Grid.grid_t2_deterministic_marginal_counterexample",
            ],
            "classification": "定理适用范围的过度外推",
            "claim_taxonomy": {
                "fixed_information_state_risk_optimal": "proved",
                "joint_policy_expected_reward_optimal": "computed_for_declared_finite_space",
                "static_optimum_implies_joint_conditional_calibration": (
                    "explicit_counterexample" if reporting_gap > 0 else "unresolved"
                ),
                "joint_policy_optimum_preserves_accuracy_order": bridge_three,
                "finite_sample_training_reachable": "unresolved",
            },
            "primary_sources": [
                "arXiv:2507.16806v2, iclr2026_conference.tex L216: joint (y,q) maximization claim",
                "arXiv:2507.16806v2, iclr2026_conference.tex L387-413: Theorem 1 fixed-p_y calibration and correctness",
                "arXiv:2507.16806v2, iclr2026_conference.tex L405-407: deterministic post-prediction outcome footnote",
                "arXiv:2507.16806v2, iclr2026_conference.tex L1398-1413, L1488-1491: calibration and Brier proof",
            ],
            "semantics": {
                "environment_kind": environment.kind.value,
                "pre_answer_information": environment.pre_answer_information,
                "reporting_information": environment.reporting_information,
                "marginal_information": document.marginal_information,
            },
            "counterexample": {
                "conditional_optimum": reporting.as_dict(),
                "marginal_optimum": marginal.as_dict(),
                "joint_accuracy_inversion": inversion,
                "full_distribution": [
                    self._atom(row, evaluator, reporting)
                    for row in environment.trajectories
                ],
                "minimality": self._minimality(document),
            },
            "bridges": [
                {
                    "id": "T2-BP1-fixed-state-reporting-optimum",
                    "status": "proved",
                    "statement": "固定每个信息状态的条件正确率，逐状态期望奖励最大化时 Q=p_cond；这是 Brier properness 的条件化。",
                },
                {
                    "id": "T2-BP2-marginal-implies-conditional-optimum",
                    "status": "explicit_counterexample" if reporting_gap > 0 else "unresolved",
                    "witness_result": "strict_gap" if reporting_gap > 0 else "no_strict_gap",
                    "statement": "边际信息状态上的最优置信度蕴含更细报告信息状态上的条件最优。",
                },
                {
                    "id": "T2-BP3-joint-optimum-preserves-accuracy-order",
                    "status": bridge_three,
                    "statement": "跨策略联合期望奖励最优蕴含边际正确率最优；需区分完整信息下的确定性 verifier 与随机潜在正确性。",
                },
                {
                    "id": "T2-BP4-finite-sample-training-reachability",
                    "status": "unresolved",
                    "statement": "有限样本、非平稳策略梯度能够达到联合总体最优；没有本片的收敛证据。",
                },
            ],
            "preserved_criticisms": {
                "properness": "Brier properness 未被否定：固定完整报告状态时 q=p_cond 严格最优。",
                "variance_identity": "最初候选恒等式 E[p_F²]-E[C]=Var(p_F) 被否定；正确式为 E[p_F²]=Var(p_F)+E[C]²，差值另含边际 Bernoulli 方差项。",
                "risk_unbiasedness": "单次 Brier score 对条件 Brier 风险无偏，不构成本反例。",
                "estimator": "本片不评价 self-inclusive/leave-one-out 估计器，沿用 #57 定理边界。",
                "deterministic_accuracy": "最初候选批评『确定性 verifier 的联合最优也可降低正确率』被否定：完整报告状态决定正确性时 E[c_det²]=E[c_det]。",
                "affine_reward": "『代码奖励与正文 Eq8 目标不同』被否定：格式有效时代码主奖励精确为 1+Eq8/2。",
                "bimodal_scope": "双峰奖励属于判定型置信度，不参与概率型 Brier properness 反证。",
            },
            "limitations": [
                "这是合成有限环境的存在性反例，不是论文实验轨迹上的频率证据。",
                "有限网格只裁决该网格；Bayes act 必须包含在声明网格中，不能由网格推出连续全称定理。",
                "随机反例只针对把后续信息状态混入 p_y 的跨策略外推，不声称定理 1 的逐点证明有误。",
            ],
        }
        if include_rewards:
            if document.reward_comparison is None:
                raise AuditDeclarationError("--reward-comparison requires a reward_comparison declaration")
            report["reward_comparison"] = RewardComparisonReport().build(
                document.reward_comparison
            )
        return report

    def _accuracy_inversion(
        self, evaluator: JointPolicyEvaluator, environment: JointPolicyEnvironment
    ) -> dict[str, Any] | None:
        optimized = evaluator.optimize_joint(environment)
        if optimized is None:
            return None
        reward_best, accuracy_best, reward_answer, accuracy_answer = optimized
        inverted = (
            reward_best.expected_reward > accuracy_best.expected_reward
            and reward_best.accuracy < accuracy_best.accuracy
        )
        for result in (reward_best, accuracy_best):
            result.optimal_confidence_by_group.update(
                self._reporting_confidences(environment, result)
            )
        return {
            "status": (
                "explicit_counterexample" if inverted else "proved_for_declared_finite_space"
            ),
            "reward_optimal_policy": dict(reward_best.as_dict(), answer=reward_answer),
            "accuracy_optimal_policy": dict(accuracy_best.as_dict(), answer=accuracy_answer),
            "pre_answer_conditional_rates": self._pre_answer_rates(environment),
            "note": "候选答案的后续条件分布独立比较；不要把报告后的 p_cond 当作答题前的正确率。",
        }

    @staticmethod
    def _reporting_confidences(
        environment: JointPolicyEnvironment, evaluation: PolicyEvaluation
    ) -> dict[str, Fraction]:
        return {
            row.information_state_id: evaluation.confidence_by_atom[row.atom_id]
            for row in environment.trajectories
            if row.weight > 0 and row.atom_id in evaluation.confidence_by_atom
        }

    @staticmethod
    def _pre_answer_rates(environment: JointPolicyEnvironment) -> dict[str, str]:
        rates = {}
        for answer in environment.supports("answer"):
            rows = [row for row in environment.trajectories if row.solve_segment == answer]
            mass = sum((row.weight for row in rows), Fraction(0))
            rates[answer] = str(
                sum((row.weight * row.rate for row in rows), Fraction(0)) / mass
            )
        return rates

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BayesAct", theorem="Frontier.Mechanism.expectedReward_closed_form"),
        relation=Relation(
            id="confidence.atom",
            property="Serialize the conditional paper reward.",
            conditions=(Condition("domain", "Finite atom with unit rate and report"),),
            mapping={"p": "row.rate", "q": "optimal_confidence"},
            tests=(
                "tests/audit/test_joint_policy_cli.py::TestJointPolicyCli::test_stochastic_latent_joint_optimum_strictly_reverses_accuracy",
            ),
        ),
    )
    def _atom(
        row: TrajectoryAtom,
        evaluator: JointPolicyEvaluator,
        optimum: PolicyEvaluation,
    ) -> dict[str, str | None]:
        confidence = optimum.confidence_by_atom.get(row.atom_id, Fraction(0))
        return {
            "atom_id": row.atom_id,
            "prompt": row.prompt_id,
            "solve_segment": row.solve_segment,
            "information_state": row.information_state_id,
            "weight": str(row.weight),
            "outcome": str(row.outcome),
            "conditional_rate": str(row.conditional_rate),
            "optimal_confidence": str(confidence),
            "optimal_eq8_reward": str(
                row.rate * (1 - (1 - confidence) ** 2) + (1 - row.rate) * (-confidence**2)
            ),
            "optimal_paper_code_reward": str(evaluator.expected_reward(row.rate, confidence)),
        }

    @staticmethod
    def _minimality(document: JointPolicyDocument) -> dict[str, Any]:
        environment = document.environment
        positive = [row for row in environment.trajectories if row.weight > 0]
        distinct_states = {row.information_state_id for row in positive}
        if environment.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            reason = (
                "一个正概率报告状态不能同时有不同确定性 verifier 结果；"
                "此见证仅一个共享答案组与两个正概率报告状态，再删任一原子都会消除条件偏差。"
            )
        else:
            reason = (
                "严格倒置至少需要两个候选答案；低正确率候选又至少需要两个正概率报告状态以产生严格正的 p_cond 方差。"
                "本见证恰好为两状态 A 与单状态 B，删除任一正概率组成部分均不再形成该严格倒置。"
            )
        return {
            "positive_support_atoms": len(positive),
            "positive_reporting_states": len(distinct_states),
            "reason": reason,
        }

    @staticmethod
    def render(report: dict[str, Any]) -> str:
        lines = [f"联合策略审计 [{report['environment_id']}]: {report['status']}"]
        for row in report["bridges"]:
            lines.append(f"{row['id']}: {row['status']}")
        return "\n".join(lines)
