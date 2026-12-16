"""JSON/CLI adapter for the offline information-state research audit."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cygnus.audit.estimator import FrozenRolloutPolicy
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
        return LoadedClaim(raw, witness, reward, claims, study)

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
        lines.append(f"输入 SHA-256: {report['input_sha256']}")
        return "\n".join(lines)
