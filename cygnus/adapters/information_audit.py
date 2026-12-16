"""JSON/CLI adapter for the offline information-state research audit."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cygnus.audit.estimator import (
    BaselineKind,
    ConfidenceLaw,
    ConfidenceMode,
    FrozenRolloutPolicy,
)
from cygnus.audit.evaluation import RewardShapeKind, RewardSpec
from cygnus.audit.model import (
    AuditDeclarationError,
    BernoulliOutcomeLaw,
    DeterministicScoring,
    DeterministicVerifier,
    EnvironmentKind,
    InformationState,
    JointAtom,
    JointDistribution,
    JointWitness,
    SolveSegment,
    StochasticLatentEnvironment,
)
from cygnus.audit.policy_optimization import (
    MonteCarloBudget,
    OptimizationReward,
    OptimizationRewardKind,
    OptimizationThresholds,
    PolicyAction,
    PolicyActionSpace,
    PolicyOptimizationArmSpec,
    PolicyOptimizationSpec,
    PolicyDistribution,
)
from cygnus.audit.service import AuditOutcome, PropositionClaim
from cygnus.audit.study import (
    EstimatorStudyOutcome,
    EstimatorStudySpec,
    RolloutAtomFactory,
    WeightingRuleFactory,
)


@dataclass(frozen=True)
class SoftwareVersions:
    """Traceable runtime and proof-toolchain versions."""

    python_version: str
    package_version: str
    lean_toolchain: str
    mathlib_rev: str

    def as_dict(self) -> dict[str, str]:
        return {
            "python_version": self.python_version,
            "package_version": self.package_version,
            "lean_toolchain": self.lean_toolchain,
            "mathlib_rev": self.mathlib_rev,
        }


class SoftwareVersionReader:
    """Reads runtime and pinned Lean/Mathlib versions from explicit repo files."""

    def read(self, root: Path) -> SoftwareVersions:
        toolchain_path = root / "proofs" / "lean-toolchain"
        manifest_path = root / "proofs" / "lake-manifest.json"
        pyproject_path = root / "pyproject.toml"
        toolchain = (
            toolchain_path.read_text(encoding="utf-8").strip()
            if toolchain_path.is_file()
            else "unknown"
        )
        mathlib_rev = "unknown"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for package in manifest.get("packages", []):
                if package.get("name") == "mathlib":
                    mathlib_rev = str(package.get("rev", "unknown"))
        package_version = "0.1.0"
        if pyproject_path.is_file():
            for line in pyproject_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("version = "):
                    package_version = line.split("=", 1)[1].strip().strip('"')
        return SoftwareVersions(
            python_version=platform.python_version(),
            package_version=package_version,
            lean_toolchain=toolchain,
            mathlib_rev=mathlib_rev,
        )


@dataclass(frozen=True)
class LoadedClaim:
    """Raw input bytes, parsed witness, reward, and claims."""

    raw_bytes: bytes
    witness: JointWitness
    reward: RewardSpec
    claims: tuple[PropositionClaim, ...]
    estimator_study: EstimatorStudySpec | None = None
    policy_optimization: PolicyOptimizationSpec | None = None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw_bytes).hexdigest()


class ClaimDocumentReader:
    """Parses and validates the researcher's explicit JSON declaration."""

    def read(self, path: Path) -> LoadedClaim:
        raw = path.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditDeclarationError(f"invalid JSON input: {exc}") from exc
        if not isinstance(payload, dict):
            raise AuditDeclarationError("top-level declaration must be a JSON object")
        if payload.get("schema_version") != 1:
            raise AuditDeclarationError("schema_version must be 1")
        if "p" in payload:
            raise AuditDeclarationError(
                "unqualified cross-layer 'p' is forbidden; declare c_det or p_cond(F) explicitly"
            )
        witness = self._witness(payload)
        reward = self._reward(payload)
        claims = self._claims(payload)
        study = self._estimator_study(payload)
        optimization = self._policy_optimization(payload)
        return LoadedClaim(raw, witness, reward, claims, study, optimization)

    @staticmethod
    def _fraction(value: Any, field: str) -> Fraction:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise AuditDeclarationError(f"{field} must be an exact rational string")
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise AuditDeclarationError(f"invalid rational for {field}: {value!r}") from exc

    def _witness(self, payload: dict[str, Any]) -> JointWitness:
        state_raw = payload.get("information_state")
        if not isinstance(state_raw, dict):
            raise AuditDeclarationError("missing information_state declaration")
        state = InformationState(
            state_id=str(state_raw["id"]),
            sigma_algebra=str(state_raw["sigma_algebra"]),
            contains=tuple(state_raw.get("contains", ())),
            excludes=tuple(state_raw.get("excludes", ())),
        )
        env_raw = payload.get("environment")
        if not isinstance(env_raw, dict):
            raise AuditDeclarationError("missing environment declaration")
        if "p" in env_raw or env_raw.get("latent_correctness_symbol") == "p":
            raise AuditDeclarationError(
                "unqualified cross-layer 'p' is forbidden in environment; "
                "declare c_det(F) or p_cond(F) explicitly"
            )
        try:
            kind = EnvironmentKind(env_raw["kind"])
        except (KeyError, ValueError) as exc:
            raise AuditDeclarationError(
                "environment.kind must be deterministic_verifier or stochastic_latent_correctness"
            ) from exc

        dist_raw = payload.get("joint_distribution")
        if not isinstance(dist_raw, list) or not dist_raw:
            raise AuditDeclarationError("joint_distribution must be a non-empty list")
        atoms: list[JointAtom] = []
        for index, item in enumerate(dist_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(f"joint_distribution[{index}] must be an object")
            conf_raw = item.get("confidence")
            if not isinstance(conf_raw, dict):
                raise AuditDeclarationError(f"joint_distribution[{index}] missing confidence")
            if conf_raw.get("kind") != "deterministic_scoring":
                raise AuditDeclarationError(
                    f"joint_distribution[{index}]: confidence must be F-measurable deterministic_scoring"
                )
            atoms.append(
                JointAtom(
                    segment=SolveSegment(str(item["solve_segment"])),
                    confidence=DeterministicScoring(
                        self._fraction(conf_raw["value"], "confidence.value")
                    ),
                    weight=self._fraction(item["weight"], "weight"),
                )
            )
        distribution = JointDistribution(tuple(atoms))

        if kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            verifier_raw = env_raw.get("verifier")
            if not isinstance(verifier_raw, dict):
                raise AuditDeclarationError(
                    "deterministic_verifier requires an explicit verifier mapping"
                )
            if "conditional_laws" in env_raw or "latent_p" in env_raw:
                raise AuditDeclarationError(
                    "incompatible environment: deterministic_verifier cannot carry Bernoulli latent laws"
                )
            mapping_raw = verifier_raw.get("mapping")
            if not isinstance(mapping_raw, dict) or not mapping_raw:
                raise AuditDeclarationError("deterministic verifier mapping is missing")
            verifier = DeterministicVerifier(
                {str(k): int(v) for k, v in mapping_raw.items()}
            )
            return JointWitness(
                witness_id=str(payload["witness_id"]),
                information_state=state,
                kind=kind,
                distribution=distribution,
                verifier=verifier,
            )

        laws_raw = env_raw.get("conditional_laws")
        if not isinstance(laws_raw, dict) or not laws_raw:
            raise AuditDeclarationError(
                "missing conditional distribution: stochastic_latent_correctness "
                "requires explicit conditional_laws per solve segment"
            )
        laws: dict[str, BernoulliOutcomeLaw] = {}
        for segment_id, spec in laws_raw.items():
            if not isinstance(spec, dict) or "p_cond" not in spec:
                raise AuditDeclarationError(
                    f"missing conditional distribution p_cond for {segment_id!r}"
                )
            laws[str(segment_id)] = BernoulliOutcomeLaw(
                self._fraction(spec["p_cond"], f"conditional_laws.{segment_id}.p_cond")
            )
        return JointWitness(
            witness_id=str(payload["witness_id"]),
            information_state=state,
            kind=kind,
            distribution=distribution,
            latent_environment=StochasticLatentEnvironment(laws),
        )

    def _reward(self, payload: dict[str, Any]) -> RewardSpec:
        raw = payload.get("reward")
        if not isinstance(raw, dict):
            raise AuditDeclarationError("missing reward declaration")
        try:
            kind = RewardShapeKind(raw["kind"])
        except (KeyError, ValueError) as exc:
            raise AuditDeclarationError(
                "reward.kind must be paper_code or paper_eq8"
            ) from exc
        coefficient = self._fraction(raw.get("brier_coefficient", "1/2"), "brier_coefficient")
        return RewardSpec(
            kind=kind,
            format_valid=bool(raw.get("format_valid", True)),
            brier_coefficient=coefficient,
        )

    def _claims(self, payload: dict[str, Any]) -> tuple[PropositionClaim, ...]:
        raw = payload.get("claims", [])
        if not isinstance(raw, list):
            raise AuditDeclarationError("claims must be a list")
        claims: list[PropositionClaim] = []
        for item in raw:
            if not isinstance(item, dict):
                raise AuditDeclarationError("each claim must be an object")
            if "p" in item:
                raise AuditDeclarationError(
                    f"claim {item.get('id')!r} uses unqualified cross-layer 'p'"
                )
            claims.append(
                PropositionClaim(
                    claim_id=str(item["id"]),
                    kind=str(item["kind"]),
                    information_state=(
                        str(item["information_state"])
                        if item.get("information_state") is not None
                        else None
                    ),
                    expected=(
                        self._fraction(item["expected"], "claim.expected")
                        if item.get("expected") is not None
                        else None
                    ),
                )
            )
        return tuple(claims)

    def _estimator_study(self, payload: dict[str, Any]) -> EstimatorStudySpec | None:
        raw = payload.get("estimator_study")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise AuditDeclarationError("estimator_study must be an object")
        if "p" in raw:
            raise AuditDeclarationError(
                "estimator_study uses unqualified cross-layer 'p'"
            )
        group_size = raw.get("group_size")
        if not isinstance(group_size, int) or isinstance(group_size, bool):
            raise AuditDeclarationError("estimator_study.group_size must be an integer")
        atoms_raw = raw.get("policy_atoms")
        if not isinstance(atoms_raw, list) or not atoms_raw:
            raise AuditDeclarationError("estimator_study.policy_atoms must be a non-empty list")
        factory = RolloutAtomFactory()
        atoms = []
        for index, item in enumerate(atoms_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(f"policy_atoms[{index}] must be an object")
            conf_raw = item.get("confidence_law")
            if not isinstance(conf_raw, list) or not conf_raw:
                raise AuditDeclarationError(
                    f"policy_atoms[{index}].confidence_law must be a non-empty list"
                )
            support = []
            for entry in conf_raw:
                if not isinstance(entry, dict):
                    raise AuditDeclarationError("confidence_law entries must be objects")
                support.append(
                    (
                        self._fraction(entry["value"], "confidence_law.value"),
                        self._fraction(entry.get("weight", "1"), "confidence_law.weight"),
                    )
                )
            atoms.append(
                factory.create(
                    segment_id=str(item["solve_segment"]),
                    score=self._fraction(item["log_prob_score"], "log_prob_score"),
                    weight=self._fraction(item["weight"], "policy_atom.weight"),
                    confidence=tuple(support),
                )
            )
        weighting_factory = WeightingRuleFactory()
        weightings: list[tuple[str, Any]] = []
        for entry in raw.get("weighted_baselines", []):
            if not isinstance(entry, dict):
                raise AuditDeclarationError("weighted_baselines entries must be objects")
            weights_raw = entry.get("weights")
            weights = (
                {
                    str(key): self._fraction(value, f"weights.{key}")
                    for key, value in weights_raw.items()
                }
                if isinstance(weights_raw, dict)
                else None
            )
            rule = weighting_factory.create(str(entry["kind"]), weights)
            weightings.append((str(entry.get("id", entry["kind"])), rule))
        return EstimatorStudySpec(
            group_size=group_size,
            policy=FrozenRolloutPolicy(group_size=group_size, atoms=tuple(atoms)),
            weightings=tuple(weightings),
            monte_carlo_replicates=int(raw.get("monte_carlo_replicates", 0)),
            monte_carlo_seed=int(raw.get("monte_carlo_seed", 20261216)),
        )


    def _confidence_law_entries(self, raw: Any, field: str) -> ConfidenceLaw:
        if not isinstance(raw, list) or not raw:
            raise AuditDeclarationError(f"{field} must be a non-empty list")
        support = []
        for entry in raw:
            if not isinstance(entry, dict):
                raise AuditDeclarationError(f"{field} entries must be objects")
            support.append(
                (
                    self._fraction(entry["value"], f"{field}.value"),
                    self._fraction(entry.get("weight", "1"), f"{field}.weight"),
                )
            )
        return ConfidenceLaw(tuple(support))

    def _policy_optimization(
        self, payload: dict[str, Any]
    ) -> PolicyOptimizationSpec | None:
        raw = payload.get("policy_optimization")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise AuditDeclarationError("policy_optimization must be an object")
        if "p" in raw:
            raise AuditDeclarationError(
                "policy_optimization uses unqualified cross-layer 'p'"
            )
        actions_raw = raw.get("actions")
        if not isinstance(actions_raw, list) or not actions_raw:
            raise AuditDeclarationError("policy_optimization.actions must be a non-empty list")
        actions: list[PolicyAction] = []
        for index, item in enumerate(actions_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(f"policy_optimization.actions[{index}] must be an object")
            if "p" in item:
                raise AuditDeclarationError(
                    f"policy_optimization.actions[{index}] uses unqualified cross-layer 'p'"
                )
            if not item.get("action_id"):
                raise AuditDeclarationError(
                    f"policy_optimization.actions[{index}] missing action_id"
                )
            confidence_law = self._confidence_law_entries(
                item.get("confidence_law"),
                f"policy_optimization.actions[{index}].confidence_law",
            )
            actions.append(
                PolicyAction(
                    action_id=str(item["action_id"]),
                    segment=SolveSegment(str(item["solve_segment"])),
                    confidence_law=confidence_law,
                )
            )
        space = PolicyActionSpace(tuple(actions))
        initial_raw = raw.get("initial_weights")
        if not isinstance(initial_raw, dict):
            raise AuditDeclarationError(
                "policy_optimization.initial_weights must be an object keyed by action_id"
            )
        missing = [action_id for action_id in space.action_ids if action_id not in initial_raw]
        extra = [key for key in initial_raw if key not in space.action_ids]
        if missing or extra:
            raise AuditDeclarationError(
                f"policy_optimization.initial_weights must match action ids exactly "
                f"(missing={missing}, extra={extra})"
            )
        initial = PolicyDistribution(
            space,
            tuple(
                self._fraction(initial_raw[action_id], f"initial_weights.{action_id}")
                for action_id in space.action_ids
            ),
        )
        group_size = raw.get("group_size")
        steps = raw.get("steps")
        for name, value in (("group_size", group_size), ("steps", steps)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise AuditDeclarationError(
                    f"policy_optimization.{name} must be an integer"
                )
        step_size = self._fraction(
            raw.get("step_size"), "policy_optimization.step_size"
        )
        arms_raw = raw.get("arms")
        if not isinstance(arms_raw, list) or not arms_raw:
            raise AuditDeclarationError("policy_optimization.arms must be a non-empty list")
        arms: list[PolicyOptimizationArmSpec] = []
        for index, item in enumerate(arms_raw):
            if not isinstance(item, dict):
                raise AuditDeclarationError(f"policy_optimization.arms[{index}] must be an object")
            if "p" in item:
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}] uses unqualified cross-layer 'p'"
                )
            reward_raw = item.get("reward")
            if not isinstance(reward_raw, dict):
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}].reward must be an object"
                )
            if "p" in reward_raw:
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}].reward uses unqualified cross-layer 'p'"
                )
            try:
                reward_kind = OptimizationRewardKind(reward_raw.get("kind"))
            except ValueError as exc:
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}].reward.kind must be "
                    "paper_code, paper_eq8, or brier_extra"
                ) from exc
            if reward_kind is OptimizationRewardKind.BRIER_EXTRA:
                if "extra_weight" not in reward_raw:
                    raise AuditDeclarationError(
                        f"policy_optimization.arms[{index}].reward requires extra_weight "
                        "for brier_extra"
                    )
                extra_weight = self._fraction(
                    reward_raw["extra_weight"],
                    f"policy_optimization.arms[{index}].reward.extra_weight",
                )
            else:
                extra_weight = Fraction(0)
                if reward_raw.get("extra_weight") not in (None, 0, "0"):
                    raise AuditDeclarationError(
                        f"policy_optimization.arms[{index}].reward.extra_weight "
                        "is only valid for brier_extra"
                    )
            try:
                baseline = BaselineKind(item.get("baseline"))
            except ValueError as exc:
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}].baseline must be "
                    "self_inclusive, scale_compensated, or leave_one_out"
                ) from exc
            try:
                confidence_mode = ConfidenceMode(item.get("confidence_mode"))
            except ValueError as exc:
                raise AuditDeclarationError(
                    f"policy_optimization.arms[{index}].confidence_mode must be "
                    "sampled or exact_expectation"
                ) from exc
            arms.append(
                PolicyOptimizationArmSpec(
                    arm_id=str(item["arm_id"]),
                    reward=OptimizationReward(reward_kind, extra_weight),
                    baseline=baseline,
                    confidence_mode=confidence_mode,
                )
            )
        thresholds_raw = raw.get("thresholds", {})
        if not isinstance(thresholds_raw, dict):
            raise AuditDeclarationError("policy_optimization.thresholds must be an object")
        thresholds = OptimizationThresholds(
            low_confidence_max=(
                self._fraction(
                    thresholds_raw["low_confidence_max"],
                    "policy_optimization.thresholds.low_confidence_max",
                )
                if "low_confidence_max" in thresholds_raw
                else Fraction(1, 10)
            ),
            saturation_min=(
                self._fraction(
                    thresholds_raw["saturation_min"],
                    "policy_optimization.thresholds.saturation_min",
                )
                if "saturation_min" in thresholds_raw
                else Fraction(9, 10)
            ),
        )
        mc_raw = raw.get("monte_carlo", {})
        if not isinstance(mc_raw, dict):
            raise AuditDeclarationError("policy_optimization.monte_carlo must be an object")
        seed = mc_raw.get("seed", 20261216)
        groups_per_step = mc_raw.get("groups_per_step", 1)
        for name, value in (("seed", seed), ("groups_per_step", groups_per_step)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise AuditDeclarationError(
                    f"policy_optimization.monte_carlo.{name} must be an integer"
                )
        return PolicyOptimizationSpec(
            study_id=str(raw.get("study_id", payload.get("witness_id", "study"))),
            group_size=group_size,
            steps=steps,
            step_size=step_size,
            initial=initial,
            arms=tuple(arms),
            thresholds=thresholds,
            monte_carlo=MonteCarloBudget(seed=seed, groups_per_step=groups_per_step),
        )


class AuditReportSerializer:
    """Builds the machine-readable JSON report and human-readable summary."""

    def __init__(self, root: Path) -> None:
        self.version_reader = SoftwareVersionReader()
        self.root = root

    def build_report(
        self,
        loaded: LoadedClaim,
        outcome: AuditOutcome,
        study: EstimatorStudyOutcome | None = None,
        policy_optimization: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        witness = outcome.witness
        state = witness.information_state
        if witness.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            rate_symbol = f"c_det({state.state_id})"
        else:
            rate_symbol = f"p_cond({state.state_id}) = P(C=1 | {state.state_id})"
        report = {
            "status": "refuted" if outcome.has_refutation else "ok",
            "schema_version": 1,
            "witness_id": witness.witness_id,
            "input_sha256": loaded.sha256,
            "software": self.version_reader.read(self.root).as_dict(),
            "semantics": {
                "information_state": f"{state.state_id}: {state.sigma_algebra}",
                "environment_kind": witness.kind.value,
                "environment_label": witness.kind.label_zh,
                "latent_correctness_symbol": (
                    f"c_det({state.state_id})"
                    if witness.kind is EnvironmentKind.DETERMINISTIC_VERIFIER
                    else "C | F_solve ~ Bernoulli(p_cond(F_solve))"
                ),
                "conditional_rate_symbol": rate_symbol,
                "confidence_semantics": "deterministic_scoring (F-measurable Q)",
                "reward_shape": outcome.reward.kind.value,
                "estimator_study": study is not None,
            },
            "summary": outcome.summary.as_dict(),
            "marginal_calibration_gap": str(
                abs(
                    outcome.summary.expected_confidence
                    - outcome.summary.marginal_correctness_rate
                )
            ),
            "claim_results": [item.as_dict() for item in outcome.claim_results],
            "limitations": [
                "有限见证的精确有理数枚举，不依赖 Monte Carlo 采样。",
                "仅建立条件风险与期望奖励的数学基线，不宣称 RLCR 整体有误。",
            ],
        }
        if study is not None:
            report["estimator_study"] = study.as_dict()
            report["limitations"] = report["limitations"] + [
                "估计器对照只在有限冻结策略原型上精确成立；缺少真实 log-prob/token "
                "材料时不能外推到真实 LLM 训练。",
                "Monte Carlo 行只用于核对精确枚举与报告口径，不替代精确值。",
            ]
        if policy_optimization is not None:
            policy_optimization["formalization"] = {
                "lean_module": "proofs/Frontier/Audit/PolicyOptimization.lean",
                "proved": [
                    "policy_sum_target_eq_zero",
                    "policy_update_sum_one",
                    "policy_update_nonnegative",
                    "policy_update_objective_gain",
                    "policy_update_gain_of_unclipped",
                    "policy_update_gain_nonnegative",
                    "policy_update_gain_strict_of_target_ne_zero",
                    "policy_target_zero_of_constant_reward",
                    "policy_update_stationary_of_zero_gradient",
                ],
                "reused_lemmas": [
                    "audit_self_inclusive_scaling",
                    "audit_loo_unbiased",
                    "audit_scale_compensated_bias",
                    "audit_rao_blackwell_variance_nonincreasing",
                    "audit_zero_variance_group_no_signal",
                ],
                "not_formalized": [
                    "本实例的逐步精确有理数轨迹由 scripts/recompute_policy_optimization.py 独立复算，未在 Lean 中逐项形式化。",
                    "有限策略空间/有限置信度网格之外的真实 LLM 训练与 log-prob 估计未形式化，也不能由本报告外推。",
                ],
            }
            report["policy_optimization"] = policy_optimization
            report["limitations"] = report["limitations"] + [
                "T5 精确有限策略优化只在可枚举有限动作空间和冻结有理数定律上成立；"
                "静态最优（Bayes act）不代表迭代可达，反之迭代终点也不自动是静态最优。",
                "Monte Carlo 路径与精确参考路径共享初始化、动作空间、步数与种子，但策略发散后"
                "共同随机数只保证同位置的均匀流相同，不保证各臂观测同一动作轨迹。",
                "真实 LLM 的策略空间巨大、log-prob 与置信度并非冻结有限分布，本报告结论不能外推。",
            ]
        return report

    def render_human(self, report: dict[str, Any]) -> str:
        semantics = report["semantics"]
        summary = report["summary"]
        lines = [
            f"信息状态审计 [{report['witness_id']}]: {semantics['environment_kind']} "
            f"({semantics['environment_label']})",
            f"信息状态: {semantics['information_state']}",
            f"条件正确率语义: {semantics['conditional_rate_symbol']}",
            f"期望条件 Brier 风险: {summary['expected_brier_risk']} "
            f"(最小 {summary['minimum_expected_brier_risk']})",
            f"期望论文代码奖励: {summary['expected_reward']} "
            f"(最优 {summary['optimal_expected_reward']})",
        ]
        for claim in report["claim_results"]:
            lines.append(f"命题 {claim['id']}: {claim['status']} — {claim['detail']}")
        study = report.get("estimator_study")
        if study is not None:
            lines.append(f"估计器对照目标梯度 E[R·D̄]: {study['target_gradient']}")
            for arm in study["arms"]:
                lines.append(
                    f"  臂 {arm['arm_id']} ({arm['confidence_mode']}): "
                    f"E[G]={arm['expected_gradient']} bias={arm['bias']} "
                    f"Var={arm['gradient_variance']} SNR²={arm['squared_signal_to_noise']} "
                    f"零信号={arm['is_zero_signal']}"
                )
                if arm["conditional_variance_share"] is not None:
                    lines.append(
                        f"    Rao–Blackwell 条件方差占比 = {arm['conditional_variance_share']}"
                    )
                if arm["weighted_diagnostics"] is not None:
                    lines.append(
                        f"    加权无偏条件 E[b·D̄] = "
                        f"{arm['weighted_diagnostics']['E_baseline_times_mean_score']}；"
                        f"{arm['weighted_diagnostics']['limiting_factor']}"
                    )
            for row in study["monte_carlo"]:
                lines.append(
                    f"  MC {row['arm_id']} (replicates={row['replicates']}): "
                    f"mean={row['mean_gradient']} 方差={row['variance_of_estimator']} "
                    f"随机outcome抽样={row['stochastic_outcome_replicates']}"
                )
            lines.append(
                f"确定性 verifier 调用次数: {study['deterministic_verifier_calls']}"
            )
            lines.append(f"估计器首选: {study['recommendation']['preferred_arm']}")
            lines.append(f"推荐依据: {study['recommendation']['rationale']}")
        optimization = report.get("policy_optimization")
        if optimization is not None:
            lines.append(
                f"有限策略优化研究 [{optimization['study']['study_id']}]: "
                f"K={optimization['study']['group_size']} steps={optimization['study']['steps']} "
                f"步长={optimization['study']['step_size']} "
                f"环境={optimization['study']['environment_kind']}"
            )
            lines.append(f"初始策略: {optimization['initial_policy']}")
            for arm in optimization["arms"]:
                exact = arm["exact_reference"]["analysis"]
                mc = arm["monte_carlo"]["analysis"]
                static = arm["static_optimum"]
                lines.append(
                    f"  臂 {arm['arm']['arm_id']} ({arm['arm']['reward']['id']}, "
                    f"{arm['arm']['baseline']}, {arm['arm']['confidence_mode']}): "
                    f"精确 {exact['initial_objective']}→{exact['terminal_objective']} "
                    f"准确率={exact['terminal_accuracy']} "
                    f"静态最优动作={static['chosen_action']} "
                    f"终态静态奖励差={exact['terminal_static_reward_gap']} "
                    f"首次退化={exact['first_degeneration']} "
                    f"首次零信号={exact['first_signal_loss']} "
                    f"MC 终态={mc['terminal_objective']}"
                )
            rec = optimization["recommendation"]
            lines.append(f"T5 选择: {rec['choice']} (首选臂: {rec['preferred_arm']})")
            lines.append(f"T5 依据: {rec['rationale']}")
            lines.append(
                "T5 未形式化边界: "
                + "；".join(optimization["formalization"]["not_formalized"])
            )
        lines.append(f"输入 SHA-256: {report['input_sha256']}")
        return "\n".join(lines)
