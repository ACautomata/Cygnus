"""Domain objects for information states, environments, and finite joint laws."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class AuditDeclarationError(ValueError):
    """A missing or incompatible information-state declaration."""


class EnvironmentKind(Enum):
    """The two outcome semantics that must never share an unqualified ``p``."""

    DETERMINISTIC_VERIFIER = "deterministic_verifier"
    STOCHASTIC_LATENT_CORRECTNESS = "stochastic_latent_correctness"

    @property
    def label_zh(self) -> str:
        if self is EnvironmentKind.DETERMINISTIC_VERIFIER:
            return "确定性 verifier"
        return "随机潜在正确性"


@dataclass(frozen=True)
class InformationState:
    """The conditioning sigma-algebra available when confidence is reported."""

    state_id: str
    sigma_algebra: str
    contains: tuple[str, ...]
    excludes: tuple[str, ...]

    def __post_init__(self) -> None:
        if "solve_segment" not in self.contains:
            raise AuditDeclarationError(
                "information_state.contains must include 'solve_segment'"
            )
        if "latent_correctness" in self.contains:
            raise AuditDeclarationError(
                "incompatible information_state: latent_correctness cannot be measurable "
                "in the reporting information state"
            )
        if "latent_correctness" not in self.excludes:
            raise AuditDeclarationError(
                "information_state.excludes must declare 'latent_correctness'"
            )


@dataclass(frozen=True)
class SolveSegment:
    """The solve segment ``y`` (without the confidence label)."""

    segment_id: str

    def __post_init__(self) -> None:
        if not self.segment_id:
            raise AuditDeclarationError("solve_segment must be non-empty")


@dataclass(frozen=True)
class DeterministicScoring:
    """A confidence ``Q`` that is constant given the information state (𝓕-measurable)."""

    value: Fraction

    def __post_init__(self) -> None:
        if not 0 <= self.value <= 1:
            raise AuditDeclarationError("confidence value must lie in [0, 1]")

    @property
    def is_measurable(self) -> bool:
        return True


@dataclass(frozen=True)
class DeterministicVerifier:
    """A deterministic map ``c_det(y) ∈ {0, 1}`` from solve segment to outcome."""

    mapping: dict[str, int]

    def __post_init__(self) -> None:
        for segment_id, outcome in self.mapping.items():
            if outcome not in (0, 1):
                raise AuditDeclarationError(
                    f"deterministic verifier outcome for {segment_id!r} must be 0 or 1"
                )

    def outcome(self, segment: SolveSegment) -> int:
        try:
            return self.mapping[segment.segment_id]
        except KeyError as exc:
            raise AuditDeclarationError(
                f"missing deterministic verifier outcome for {segment.segment_id!r}"
            ) from exc


@dataclass(frozen=True)
class BernoulliOutcomeLaw:
    """Conditional Bernoulli law of latent correctness given a solve segment."""

    success_prob: Fraction

    def __post_init__(self) -> None:
        if not 0 <= self.success_prob <= 1:
            raise AuditDeclarationError("conditional Bernoulli rate must lie in [0, 1]")


@dataclass(frozen=True)
class StochasticLatentEnvironment:
    """Latent correctness ``C`` remains Bernoulli given the information state."""

    conditional_laws: dict[str, BernoulliOutcomeLaw]

    def law_for(self, segment: SolveSegment) -> BernoulliOutcomeLaw:
        try:
            return self.conditional_laws[segment.segment_id]
        except KeyError as exc:
            raise AuditDeclarationError(
                f"missing conditional distribution of latent correctness given "
                f"{segment.segment_id!r}"
            ) from exc


@dataclass(frozen=True)
class JointAtom:
    """One finite atom ``(y, Q, w)`` of the joint rollout distribution."""

    segment: SolveSegment
    confidence: DeterministicScoring
    weight: Fraction

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise AuditDeclarationError("joint atom weight must be nonnegative")


@dataclass(frozen=True)
class JointDistribution:
    """Finite distribution over solve segments and 𝓕-measurable confidences."""

    atoms: tuple[JointAtom, ...]

    def __post_init__(self) -> None:
        if not self.atoms:
            raise AuditDeclarationError("joint_distribution must be non-empty")
        total = sum((atom.weight for atom in self.atoms), Fraction(0))
        if total != 1:
            raise AuditDeclarationError(
                f"joint_distribution weights must sum to 1, got {total}"
            )


@dataclass(frozen=True)
class JointWitness:
    """A frozen joint distribution paired with its information-state environment."""

    witness_id: str
    information_state: InformationState
    kind: EnvironmentKind
    distribution: JointDistribution
    verifier: DeterministicVerifier | None = None
    latent_environment: StochasticLatentEnvironment | None = None

    def __post_init__(self) -> None:
        if self.kind is EnvironmentKind.DETERMINISTIC_VERIFIER:
            if self.verifier is None or self.latent_environment is not None:
                raise AuditDeclarationError(
                    "deterministic_verifier requires only a deterministic verifier"
                )
        elif self.kind is EnvironmentKind.STOCHASTIC_LATENT_CORRECTNESS:
            if self.latent_environment is None or self.verifier is not None:
                raise AuditDeclarationError(
                    "stochastic_latent_correctness requires only conditional Bernoulli laws"
                )
        else:
            raise AuditDeclarationError(f"unknown environment kind: {self.kind!r}")
