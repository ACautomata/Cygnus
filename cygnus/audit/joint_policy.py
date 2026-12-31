"""Joint-policy propositions with explicit pre-answer and reporting information."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from microscopium import Condition, Lean, Relation, check

from cygnus.audit.model import AuditDeclarationError, EnvironmentKind


@dataclass(frozen=True)
class TrajectoryAtom:
    """One prompt/solve/confidence trajectory; deterministic outcome is not sampled."""

    atom_id: str
    prompt_id: str
    solve_segment: str
    confidence: Fraction
    weight: Fraction
    outcome: int | None = None
    conditional_rate: Fraction | None = None
    reporting_state: str = ""

    def __post_init__(self) -> None:
        if self.weight < 0 or not 0 <= self.confidence <= 1:
            raise AuditDeclarationError("trajectory weight and confidence must be valid")
        if self.outcome is None and self.conditional_rate is None:
            raise AuditDeclarationError("declare outcome or conditional_rate")
        if self.outcome not in (None, 0, 1):
            raise AuditDeclarationError("deterministic outcome must be 0 or 1")
        if self.conditional_rate is not None and not 0 <= self.conditional_rate <= 1:
            raise AuditDeclarationError("conditional_rate must lie in [0, 1]")

    @property
    def rate(self) -> Fraction:
        return Fraction(self.outcome) if self.outcome is not None else self.conditional_rate

    @property
    def information_state_id(self) -> str:
        return self.reporting_state or self.atom_id


@dataclass(frozen=True)
class JointPolicyEnvironment:
    """Finite joint law and its distinct information states."""

    environment_id: str
    kind: EnvironmentKind
    pre_answer_information: str
    reporting_information: str
    trajectories: tuple[TrajectoryAtom, ...]
    reporting_actions: tuple[Fraction, ...]
    candidate_answers: tuple[str, ...] = ()
    deterministic_joint_policies: bool = False

    def __post_init__(self) -> None:
        if sum((row.weight for row in self.trajectories), Fraction(0)) != 1:
            raise AuditDeclarationError("trajectory weights must sum to one")
        if not self.reporting_actions or any(not 0 <= q <= 1 for q in self.reporting_actions):
            raise AuditDeclarationError("reporting_actions must be a non-empty grid in [0, 1]")
        groups = {}
        for row in self.trajectories:
            groups.setdefault(row.information_state_id, []).append(row)
            if self.kind is EnvironmentKind.DETERMINISTIC_VERIFIER and row.conditional_rate is not None:
                raise AuditDeclarationError("deterministic verifier must use binary outcome, not conditional_rate")
            if self.kind is EnvironmentKind.STOCHASTIC_LATENT_CORRECTNESS and (row.conditional_rate is None or row.outcome is None):
                raise AuditDeclarationError("stochastic latent correctness requires both conditional_rate and finite outcome")
        for group, rows in groups.items():
            mass = sum((row.weight for row in rows), Fraction(0))
            if mass <= 0:
                continue
            if self.kind is EnvironmentKind.DETERMINISTIC_VERIFIER and len({row.outcome for row in rows if row.weight > 0}) != 1:
                raise AuditDeclarationError("deterministic verifier outcome must be constant within reporting state")
            if self.kind is EnvironmentKind.STOCHASTIC_LATENT_CORRECTNESS:
                if len({row.conditional_rate for row in rows}) != 1:
                    raise AuditDeclarationError("conditional_rate must be constant within reporting state")
                observed = sum((row.weight * row.outcome for row in rows), Fraction(0)) / mass
                if observed != rows[0].conditional_rate:
                    raise AuditDeclarationError(f"outcome law contradicts conditional_rate for {group}")

    def validate_bayes_grid(self, marginal_level: str) -> None:
        """Finite grid must contain every exact slice Bayes act used in the report."""
        for state in {row.information_state_id for row in self.trajectories}:
            rows = [row for row in self.trajectories if row.information_state_id == state]
            mass = sum((row.weight for row in rows), Fraction(0))
            if mass == 0:
                continue
            rate = sum((row.weight * row.rate for row in rows), Fraction(0)) / mass
            if rate not in self.reporting_actions:
                raise AuditDeclarationError(f"reporting_actions omits Bayes act {rate} for {state}")
        for level in (marginal_level,):
            for group in self.supports(level):
                rows = [row for row in self.trajectories if self._group(row, level) == group]
                mass = sum((row.weight for row in rows), Fraction(0))
                rate = sum((row.weight * row.rate for row in rows), Fraction(0)) / mass
                if rate not in self.reporting_actions:
                    raise AuditDeclarationError(f"reporting_actions omits {level} Bayes act {rate}")

    @staticmethod
    def _group(row: TrajectoryAtom, level: str) -> str:
        return row.prompt_id if level == "prompt" else row.solve_segment

    def complete_policies(self) -> tuple[tuple[TrajectoryAtom, ...], ...]:
        """Condition candidate answer choice on the pre-answer state only."""
        if not self.deterministic_joint_policies:
            return ()
        answers = self.candidate_answers or self.supports("answer")
        prompts = self.supports("prompt")
        if not answers or not prompts:
            raise AuditDeclarationError("complete policy enumeration needs prompts and answers")
        policies: list[tuple[TrajectoryAtom, ...]] = []
        for answer in answers:
            total = sum((row.weight for row in self.trajectories if row.solve_segment == answer), Fraction(0))
            rows = tuple(
                TrajectoryAtom(
                    atom_id=row.atom_id,
                    prompt_id=row.prompt_id,
                    solve_segment=answer,
                    confidence=Fraction(0),
                    weight=row.weight / total,
                    outcome=row.outcome,
                    conditional_rate=row.conditional_rate,
                    reporting_state=row.reporting_state,
                )
                for row in self.trajectories
                if row.solve_segment == answer
            )
            policies.append(rows)
        return tuple(policies)

    def supports(self, key: str) -> tuple[str, ...]:
        values = {"prompt": "prompt_id", "answer": "solve_segment"}.get(key)
        if values is None:
            raise AuditDeclarationError(f"unsupported marginal information: {key}")
        return tuple(dict.fromkeys(getattr(row, values) for row in self.trajectories))


@dataclass(frozen=True)
class PolicyEvaluation:
    """Expected paper-code reward, accuracy and confidence gap of one complete policy."""

    policy_name: str
    expected_reward: Fraction
    accuracy: Fraction
    expected_brier_risk: Fraction
    confidence_by_atom: dict[str, Fraction]
    optimal_confidence_by_group: dict[str, Fraction]
    equations: dict[str, str]

    def as_dict(self) -> dict[str, object]:
        return {
            "policy_name": self.policy_name,
            "expected_reward": str(self.expected_reward),
            "accuracy": str(self.accuracy),
            "expected_brier_risk": str(self.expected_brier_risk),
            "equations": self.equations,
            "confidence_by_atom": {key: str(value) for key, value in self.confidence_by_atom.items()},
            "optimal_confidence_by_answer" if self.policy_name == "answer_optimum" else "confidence_by_information_state": {key: str(value) for key, value in self.optimal_confidence_by_group.items()},
        }


class JointPolicyEvaluator:
    """Maximizes reporting on the declared finite grid, holding trajectories fixed."""

    def evaluate(self, environment: JointPolicyEnvironment, level: str) -> PolicyEvaluation:
        if level == "reporting":
            reports = {}
            for state in {row.information_state_id for row in environment.trajectories}:
                rows = [row for row in environment.trajectories if row.information_state_id == state]
                mass = sum((row.weight for row in rows), Fraction(0))
                if mass == 0:
                    continue
                rate = sum((row.weight * row.rate for row in rows), Fraction(0)) / mass
                q = max(environment.reporting_actions, key=lambda value: self.expected_reward(rate, value))
                for row in rows:
                    reports[row.atom_id] = q
            return self._score(environment, "reporting_optimum", reports)
        if level not in ("prompt", "answer"):
            raise AuditDeclarationError("level must be prompt, answer or reporting")
        reports: dict[str, Fraction] = {}
        optima: dict[str, Fraction] = {}
        for key in environment.supports(level):
            rows = [row for row in environment.trajectories if self._key(row, level) == key]
            mass = sum((row.weight for row in rows), Fraction(0))
            best: tuple[Fraction, Fraction] | None = None
            for q in environment.reporting_actions:
                value = sum(
                    (row.weight * self.expected_reward(row.rate, q) for row in rows), Fraction(0)
                )
                if best is None or value > best[0]:
                    best = (value, q)
            assert best is not None
            optima[key] = best[1]
            for row in rows:
                reports[row.atom_id] = best[1]
        result = self._score(environment, f"{level}_optimum", reports)
        result.optimal_confidence_by_group.update(optima)
        return result

    def optimize_joint(self, environment: JointPolicyEnvironment) -> tuple[PolicyEvaluation, PolicyEvaluation, str, str] | None:
        policies = environment.complete_policies()
        if not policies:
            return None
        evaluated = []
        for rows in policies:
            sub = JointPolicyEnvironment(
                environment_id=environment.environment_id,
                kind=environment.kind,
                pre_answer_information=environment.pre_answer_information,
                reporting_information=environment.reporting_information,
                trajectories=rows,
                reporting_actions=environment.reporting_actions,
            )
            evaluated.append((rows[0].solve_segment, self.evaluate(sub, "reporting")))
        return (
            max(evaluated, key=lambda row: row[1].expected_reward)[1],
            max(evaluated, key=lambda row: row[1].accuracy)[1],
            max(evaluated, key=lambda row: row[1].expected_reward)[0],
            max(evaluated, key=lambda row: row[1].accuracy)[0],
        )

    @check(
        Lean(project="cygnus", module="Frontier.Bridge.RewardIdentity", theorem="Frontier.est_reward_expectation_bridge"),
        relation=Relation(
            id="confidence.joint_score",
            property="Sum conditional paper rewards with trajectory weights.",
            conditions=(Condition("domain", "Finite normalized law and binary outcome per realization"),),
            mapping={"P": "trajectory and outcome law", "Q": "reports", "C": "realized outcome"},
            tests=(
                "tests/audit/test_joint_policy_cli.py::TestJointPolicyCli::test_stochastic_latent_joint_optimum_strictly_reverses_accuracy",
            ),
        ),
    )
    def _score(
        self,
        environment: JointPolicyEnvironment,
        name: str,
        reports: dict[str, Fraction],
    ) -> PolicyEvaluation:
        return PolicyEvaluation(
            policy_name=name,
            expected_reward=sum(
                (row.weight * self.expected_reward(row.rate, reports[row.atom_id]) for row in environment.trajectories),
                Fraction(0),
            ),
            accuracy=sum((row.weight * row.rate for row in environment.trajectories), Fraction(0)),
            expected_brier_risk=sum(
                (
                    row.weight
                    * (
                        row.rate * (1 - reports[row.atom_id]) ** 2
                        + (1 - row.rate) * reports[row.atom_id] ** 2
                    )
                    for row in environment.trajectories
                ),
                Fraction(0),
            ),
            confidence_by_atom=reports,
            optimal_confidence_by_group={},
            equations={
                "expected_paper_code_reward": "1 + 1/2 * sum(w * (c - (q-c)^2))",
                "expected_brier_risk": "sum(w * (q-c)^2)",
                "reporting_value": "1 + 1/2 * E[p_cond(F)^2] at q=p_cond(F)",
            "weighted_reward_sum": " + ".join(
                f"({row.weight})*({row.rate}-({reports[row.atom_id]}-{row.rate})^2)"
                for row in environment.trajectories
            ),
            },
        )

    @staticmethod
    def _key(row: TrajectoryAtom, level: str) -> str:
        return row.prompt_id if level == "prompt" else row.solve_segment

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BayesAct", theorem="Frontier.Mechanism.expectedReward_closed_form"),
        relation=Relation(
            id="confidence.joint_expectation",
            property="Bernoulli paper expectation equals 1 + p*q - q²/2.",
            conditions=(Condition("domain", "Rate and report in [0,1]"),),
            mapping={"p": "rate", "q": "confidence"},
            tests=(
                "tests/audit/test_joint_policy_cli.py::TestJointPolicyCli::test_stochastic_latent_joint_optimum_strictly_reverses_accuracy",
            ),
        ),
    )
    def expected_reward(rate: Fraction, confidence: Fraction) -> Fraction:
        return (
            1 + (rate * (1 - (1 - confidence) ** 2)
            + (1 - rate) * (-confidence**2)) / 2
        )
