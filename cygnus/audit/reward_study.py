"""Application service for the T3 reward-shape comparison evidence."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from cygnus.audit.exact import exact_rational
from cygnus.audit.joint_policy import JointPolicyEnvironment
from cygnus.audit.model import AuditDeclarationError, EnvironmentKind
from cygnus.audit.reward_comparison import (
    BimodalReference,
    FrozenRewardEvaluator,
    JointObjectiveEvaluation,
    RealInterval,
    ReportingLevel,
    RewardCandidate,
    RewardCandidateCatalog,
)


@dataclass(frozen=True)
class CandidateExtension:
    """A candidate explicitly added or parameterized by the declaration."""

    kind: str
    parameter: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("brier_extra", "bimodal", "logarithmic", "spherical"):
            raise AuditDeclarationError(f"unknown candidate extension kind {self.kind!r}")
        if self.kind in ("brier_extra", "bimodal"):
            if self.parameter is None:
                raise AuditDeclarationError(
                    f"candidate extension {self.kind!r} requires a parameter"
                )
            exact_rational.parse(self.parameter, f"candidate extension {self.kind} parameter")
        elif self.parameter is not None:
            raise AuditDeclarationError(
                f"candidate extension {self.kind!r} does not take a parameter"
            )


@dataclass(frozen=True)
class CounterexampleEnvironment:
    """A named environment referenced by the reward-comparison declaration."""

    name: str
    environment: JointPolicyEnvironment

    def __post_init__(self) -> None:
        if not self.name:
            raise AuditDeclarationError("counterexample environment name must be non-empty")


@dataclass(frozen=True)
class RewardComparisonDeclaration:
    """Core-owned reward-comparison declaration with already-parsed environments."""

    extra_brier_weights: tuple[str, ...] = ()
    bimodal_taus: tuple[str, ...] = ()
    counterexample_environments: tuple[CounterexampleEnvironment, ...] = ()
    deterministic_control_environment: JointPolicyEnvironment | None = None
    deterministic_control_name: str | None = None
    exclude_candidates: tuple[str, ...] = ()
    extra_candidates: tuple[CandidateExtension, ...] = ()

    def __post_init__(self) -> None:
        for weight in self.extra_brier_weights:
            parsed = exact_rational.parse(weight, "extra_brier_weights")
            if parsed < 0:
                raise AuditDeclarationError("extra Brier weight must be nonnegative")
        for tau in self.bimodal_taus:
            parsed = exact_rational.parse(tau, "bimodal_taus")
            if not 0 < parsed <= 1:
                raise AuditDeclarationError("bimodal tau must be in (0,1]")


@dataclass(frozen=True)
class RewardComparisonInput:
    """Everything the T3 comparison needs; no adapter or file-system objects."""

    environment: JointPolicyEnvironment
    marginal_information: str
    declaration: RewardComparisonDeclaration


@dataclass(frozen=True)
class ConfirmedDefect:
    """A T2 defect confirmed on the declared finite law before choosing candidates."""

    defect_id: str
    evidence: str


@dataclass(frozen=True)
class DerivedCandidate:
    """One candidate together with the audit defect and rule that produced it."""

    candidate: RewardCandidate
    origin: str
    targeted_defect: str | None
    derivation_reason: str


class RewardDefectDeriver:
    """Derives confirmed T2 defects from the declared finite environment."""

    def confirm(self, input: RewardComparisonInput) -> tuple[ConfirmedDefect, ...]:
        catalog = RewardCandidateCatalog()
        paper = catalog.paper()
        evaluator = FrozenRewardEvaluator()
        reward_best, accuracy_best = evaluator.joint_optima(paper, input.environment)
        defects: list[ConfirmedDefect] = []
        if reward_best.accuracy < accuracy_best.accuracy:
            defects.append(
                ConfirmedDefect(
                    defect_id="joint_accuracy_inversion",
                    evidence=(
                        "paper_code joint reward optimum "
                        f"{reward_best.solve_segment!r} has accuracy {reward_best.accuracy} "
                        f"below accuracy optimum {accuracy_best.solve_segment!r} "
                        f"({accuracy_best.accuracy})"
                    ),
                )
            )
        try:
            marginal_level = ReportingLevel(input.marginal_information)
        except ValueError as exc:
            raise AuditDeclarationError(
                f"unsupported marginal_information {input.marginal_information!r}"
            ) from exc
        reporting = evaluator.report_at_level(paper, input.environment, ReportingLevel.REPORTING)
        marginal = evaluator.report_at_level(paper, input.environment, marginal_level)
        if reporting.expected_reward.lower is not None and marginal.expected_reward.lower is not None:
            if reporting.expected_reward.lower > marginal.expected_reward.upper:
                defects.append(
                    ConfirmedDefect(
                        defect_id="marginal_to_conditional_bridge_failure",
                        evidence=(
                            "reporting optimum expected reward "
                            f"{reporting.expected_reward.serialize()} strictly exceeds "
                            f"marginal optimum {marginal.expected_reward.serialize()}"
                        ),
                    )
                )
        return tuple(defects)


class RewardCandidateDeriver:
    """Turns confirmed defects plus declaration extensions into a candidate set.

    Baseline ``paper_code`` is always retained. Every non-baseline derived
    candidate records the confirmed T2 defect it targets and the rule that
    produced it; declaration extensions and exclusions are recorded separately.
    """

    def __init__(self) -> None:
        self.catalog = RewardCandidateCatalog()

    def derive(
        self,
        defects: tuple[ConfirmedDefect, ...],
        declaration: RewardComparisonDeclaration,
    ) -> tuple[tuple[DerivedCandidate, ...], tuple[dict[str, str], ...]]:
        defect_ids = {defect.defect_id for defect in defects}
        derived: list[DerivedCandidate] = [
            DerivedCandidate(
                candidate=self.catalog.paper(),
                origin="baseline",
                targeted_defect=None,
                derivation_reason="paper_code is the retained baseline candidate",
            )
        ]
        excluded: list[dict[str, str]] = []
        if "joint_accuracy_inversion" in defect_ids:
            derived.append(
                DerivedCandidate(
                    candidate=self.catalog.logarithmic(),
                    origin="derived_from_confirmed_defect",
                    targeted_defect="joint_accuracy_inversion",
                    derivation_reason=(
                        "check a bounded logarithmic proper score against the confirmed "
                        "joint reward/accuracy inversion and low-rate reversal"
                    ),
                )
            )
            derived.append(
                DerivedCandidate(
                    candidate=self.catalog.spherical(),
                    origin="derived_from_confirmed_defect",
                    targeted_defect="joint_accuracy_inversion",
                    derivation_reason=(
                        "check a bounded spherical proper score and its boundary gradients "
                        "against the confirmed joint reward/accuracy inversion"
                    ),
                )
            )
            for weight in declaration.extra_brier_weights:
                derived.append(
                    DerivedCandidate(
                        candidate=self.catalog.brier(exact_rational.parse(weight, "extra_brier_weights")),
                        origin="declaration_extension",
                        targeted_defect="joint_accuracy_inversion",
                        derivation_reason=(
                            "declared extra Brier weight evaluated against the confirmed "
                            "joint accuracy inversion"
                        ),
                    )
                )
        else:
            for weight in declaration.extra_brier_weights:
                derived.append(
                    DerivedCandidate(
                        candidate=self.catalog.brier(exact_rational.parse(weight, "extra_brier_weights")),
                        origin="declaration_extension",
                        targeted_defect=None,
                        derivation_reason=(
                            "declared extra Brier weight extension; no joint accuracy "
                            "inversion was confirmed on this law"
                        ),
                    )
                )
        bimodal_defect = (
            "marginal_to_conditional_bridge_failure"
            if "marginal_to_conditional_bridge_failure" in defect_ids
            else None
        )
        for tau in declaration.bimodal_taus:
            derived.append(
                DerivedCandidate(
                    candidate=self.catalog.bimodal(exact_rational.parse(tau, "bimodal_taus")),
                    origin="declaration_extension",
                    targeted_defect=bimodal_defect,
                    derivation_reason=(
                        "declared decisive bimodal reference checked against the confirmed "
                        "marginal-to-conditional bridge failure"
                        if bimodal_defect is not None
                        else "declared decisive bimodal reference extension; no bridge "
                        "failure was confirmed on this law"
                    ),
                )
            )
        for extension in declaration.extra_candidates:
            derived.append(
                DerivedCandidate(
                    candidate=self._extension_candidate(extension),
                    origin="declaration_extension",
                    targeted_defect=sorted(defect_ids)[0] if defect_ids else None,
                    derivation_reason=(
                        "explicitly declared candidate extension evaluated alongside "
                        "the derived set"
                    ),
                )
            )
        final: list[DerivedCandidate] = []
        for item in derived:
            candidate_id = item.candidate.candidate_id
            if candidate_id in declaration.exclude_candidates and item.origin != "baseline":
                excluded.append(
                    {
                        "candidate_id": candidate_id,
                        "origin": item.origin,
                        "targeted_defect": item.targeted_defect or "none",
                        "reason": "excluded_by_declaration",
                    }
                )
                continue
            final.append(item)
        unknown_exclusions = sorted(
            set(declaration.exclude_candidates)
            - {item["candidate_id"] for item in excluded}
            - {"paper_code"}
        )
        if unknown_exclusions:
            raise AuditDeclarationError(
                f"exclude_candidates references unknown candidates: {unknown_exclusions}"
            )
        return tuple(final), tuple(excluded)

    def _extension_candidate(self, extension: CandidateExtension) -> RewardCandidate:
        if extension.kind == "brier_extra":
            assert extension.parameter is not None
            return self.catalog.brier(exact_rational.parse(extension.parameter))
        if extension.kind == "bimodal":
            assert extension.parameter is not None
            return self.catalog.bimodal(exact_rational.parse(extension.parameter))
        if extension.kind == "logarithmic":
            return self.catalog.logarithmic()
        if extension.kind == "spherical":
            return self.catalog.spherical()
        raise AuditDeclarationError(f"unknown candidate extension kind {extension.kind!r}")


class RewardComparisonReport:
    """Runs every derived or declared candidate on identical finite outcome atoms."""

    def build(self, input: RewardComparisonInput) -> dict[str, Any]:
        declaration = input.declaration
        defects = RewardDefectDeriver().confirm(input)
        candidates, excluded = RewardCandidateDeriver().derive(defects, declaration)
        environment = input.environment
        evaluator = FrozenRewardEvaluator()
        records = [
            self._candidate(derived.candidate, environment, input.marginal_information, derived)
            for derived in candidates
        ]
        counterexamples = self._counterexamples(
            [item.candidate for item in candidates], declaration
        )
        records_by_id = {record["candidate_id"]: record for record in records}
        for candidate in candidates:
            record = records_by_id[candidate.candidate.candidate_id]
            record["counterexample_results"] = counterexamples[record["candidate_id"]]
            record["decision"] = (
                "retain_baseline"
                if record["candidate_id"] == "paper_code"
                else "eliminate"
            )
            record["decision_reason"] = self._reason(record)
            record["elimination_reason"] = (
                "retained_as_paper_baseline"
                if record["candidate_id"] == "paper_code"
                else self._reason(record)
            )
        control = self._deterministic_control(
            [item.candidate for item in candidates], declaration
        )
        return {
            "schema_version": 1,
            "shared_frozen_distribution": True,
            "pairing": "same atoms, outcomes, weights and declared confidences; measured on one frozen finite law",
            "randomness": "none; deterministic exact enumeration with no resampling",
            "recommendation": "keep_paper_reward_no_replacement",
            "scope": "T3 only; T5 must decide whether to combine reward and estimator evidence",
            "candidate_count": len(records),
            "candidate_derivation": {
                "rule": (
                    "candidates are derived from T2 defects confirmed on the declared "
                    "finite law, plus explicit declaration extensions; exclusions are recorded"
                ),
                "confirmed_defects": [
                    {"defect_id": defect.defect_id, "evidence": defect.evidence}
                    for defect in defects
                ],
                "baseline": "paper_code",
                "extensions": {
                    "extra_brier_weights": list(declaration.extra_brier_weights),
                    "bimodal_taus": list(declaration.bimodal_taus),
                    "extra_candidates": [
                        {"kind": item.kind, "parameter": item.parameter}
                        for item in declaration.extra_candidates
                    ],
                    "exclude_candidates": list(declaration.exclude_candidates),
                },
                "excluded_candidates": list(excluded),
            },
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

    def _candidate(
        self,
        candidate: RewardCandidate,
        environment: JointPolicyEnvironment,
        marginal: str,
        derived: DerivedCandidate,
    ) -> dict[str, Any]:
        evaluator = FrozenRewardEvaluator()
        try:
            marginal_level = ReportingLevel(marginal)
        except ValueError as exc:
            raise AuditDeclarationError(
                f"unsupported marginal_information {marginal!r}"
            ) from exc
        conditional = evaluator.report_at_level(
            candidate, environment, ReportingLevel.REPORTING
        )
        coarse = evaluator.report_at_level(candidate, environment, marginal_level)
        joint, accuracy = evaluator.joint_optima(candidate, environment)
        paper = RewardCandidateCatalog().paper()
        return {
            "candidate_id": candidate.candidate_id,
            "candidate_origin": derived.origin,
            "targeted_defect": derived.targeted_defect,
            "derivation_reason": derived.derivation_reason,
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
            "paired_against_paper": evaluator.paired_rewards(paper, candidate, environment),
            "low_rate_monotonicity": evaluator.low_rate_scan(paper, candidate),
            "degenerate_policies": self._degenerate(candidate),
        }

    def _counterexamples(
        self,
        candidates: list[RewardCandidate],
        declaration: RewardComparisonDeclaration,
    ) -> dict[str, list[dict[str, Any]]]:
        evaluator = FrozenRewardEvaluator()
        output = {candidate.candidate_id: [] for candidate in candidates}
        for entry in declaration.counterexample_environments:
            other = entry.environment
            for candidate in candidates:
                optimum, accuracy = evaluator.joint_optima(candidate, other)
                output[candidate.candidate_id].append({
                    "input_name": entry.name,
                    "environment_id": other.environment_id,
                    "reward_optimal_answer": optimum.solve_segment,
                    "accuracy_optimal_answer": accuracy.solve_segment,
                    "reward_optimal_accuracy": str(optimum.accuracy),
                    "accuracy_optimal_accuracy": str(accuracy.accuracy),
                    "strict_accuracy_inversion": optimum.accuracy < accuracy.accuracy,
                })
        return output

    def _deterministic_control(
        self,
        candidates: list[RewardCandidate],
        declaration: RewardComparisonDeclaration,
    ) -> dict[str, Any]:
        environment = declaration.deterministic_control_environment
        if environment is None:
            raise AuditDeclarationError(
                "reward_comparison requires deterministic_control_input"
            )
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
