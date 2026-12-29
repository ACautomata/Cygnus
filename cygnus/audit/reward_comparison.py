"""Research-only reward objectives evaluated on a shared frozen finite law.

Polynomial rewards are exact. Transcendental expressions are enclosed by
truncated Taylor series with rational remainder bounds, never passed off as
exact rational values. Production reward implementations are not imported.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from enum import Enum
from fractions import Fraction
from typing import Protocol

from microscopium import Condition, Lean, Relation, check

from cygnus.audit.exact import exact_rational
from cygnus.audit.joint_policy import JointPolicyEnvironment, TrajectoryAtom
from cygnus.audit.model import AuditDeclarationError


class ReportingLevel(Enum):
    """Information level at which a confidence policy is evaluated."""

    REPORTING = "reporting"
    PROMPT = "prompt"
    ANSWER = "answer"


@dataclass(frozen=True)
class RealInterval:
    """A rational enclosure; unbounded endpoints are ordinary ±infinity markers."""

    lower: Fraction | None
    upper: Fraction | None
    unbounded: int = 0

    def __post_init__(self) -> None:
        if self.lower is None or self.upper is None:
            if not (self.lower is None and self.upper is None and self.unbounded in (-1, 1)):
                raise AuditDeclarationError("unsupported infinite interval")
            return
        if self.unbounded != 0:
            raise AuditDeclarationError("finite interval cannot carry infinity marker")
        if not isinstance(self.lower, Fraction) or not isinstance(self.upper, Fraction):
            raise AuditDeclarationError("interval endpoints must be exact rational numbers")
        if self.lower > self.upper:
            raise AuditDeclarationError("invalid real interval")

    @classmethod
    def exact(cls, value: Fraction) -> RealInterval:
        if not isinstance(value, Fraction):
            raise AuditDeclarationError("exact interval requires a Fraction")
        return cls(value, value)

    @classmethod
    def negative_infinity(cls) -> RealInterval:
        return cls(None, None, -1)

    @classmethod
    def positive_infinity(cls) -> RealInterval:
        return cls(None, None, 1)

    @property
    def is_exact(self) -> bool:
        return self.lower is not None and self.lower == self.upper

    @property
    def is_infinite(self) -> bool:
        return self.lower is None

    def serialize(self) -> str:
        if self.lower is None:
            return "-infinity" if self.unbounded < 0 else "+infinity"
        if self.is_exact:
            return str(self.lower)
        with localcontext() as context:
            context.prec = 18
            low = Decimal(self.lower.numerator) / Decimal(self.lower.denominator)
            high = Decimal(self.upper.numerator) / Decimal(self.upper.denominator)
        return f"[{self.lower}, {self.upper}] approx [{low}, {high}]"


class RationalIntervalArithmetic:
    """Operations on enclosures of finite real values."""

    def add(self, left: RealInterval, right: RealInterval) -> RealInterval:
        if left.lower is None or right.lower is None:
            raise AuditDeclarationError("infinite terms require explicit boundary handling")
        return RealInterval(left.lower + right.lower, left.upper + right.upper)

    def multiply(self, left: RealInterval, right: RealInterval) -> RealInterval:
        if left.lower is None or right.lower is None:
            raise AuditDeclarationError("infinite terms require explicit boundary handling")
        values = (
            left.lower * right.lower, left.lower * right.upper,
            left.upper * right.lower, left.upper * right.upper,
        )
        return RealInterval(min(values), max(values))

    def reciprocal(self, value: RealInterval) -> RealInterval:
        if value.lower is None or value.lower <= 0:
            raise AuditDeclarationError("reciprocal requires a positive lower bound")
        return RealInterval(1 / value.upper, 1 / value.lower)


class RewardCandidate(Protocol):
    candidate_id: str
    confidence_type: str
    proper: bool

    def reward(self, outcome: int, confidence: Fraction) -> RealInterval | Fraction: ...

    def expected_reward(self, rate: Fraction, confidence: Fraction) -> RealInterval | Fraction: ...

    def correctness_incentive(self, confidence: Fraction) -> RealInterval | Fraction: ...


@dataclass(frozen=True)
class BrierReward:
    """Paper code plus an extra Brier term of the declared weight."""

    candidate_id: str
    weight: Fraction = Fraction(0)
    confidence_type: str = "probabilistic"
    proper: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "weight", exact_rational.parse(self.weight))

    @check(
        Lean(project="cygnus", module="Frontier.Layers.Protocol", theorem="Frontier.rewardOf_true"),
        relation=Relation(
            id="confidence.reference_realization",
            property="Valid paper reward.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], extra weight zero"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_paper_reference_at_finite_actions",
            ),
        ),
    )
    def reward(self, outcome: int, confidence: Fraction) -> Fraction:
        confidence = exact_rational.parse(confidence)
        if outcome not in (0, 1) or not 0 <= confidence <= 1:
            raise AuditDeclarationError("outcome and confidence outside their domain")
        return 1 + Fraction(outcome, 2) - (1 + self.weight) * (confidence - outcome) ** 2 / 2

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BayesAct", theorem="Frontier.Mechanism.expectedReward_closed_form"),
        relation=Relation(
            id="confidence.reference_expectation",
            property="Bernoulli paper expectation.",
            conditions=(Condition("domain", "Unit rate and report, extra weight zero"),),
            mapping={"p": "rate", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_paper_reference_at_finite_actions",
            ),
        ),
    )
    def expected_reward(self, rate: Fraction, confidence: Fraction) -> Fraction:
        rate, confidence = exact_rational.parse(rate), exact_rational.parse(confidence)
        if not (0 <= rate <= 1 and 0 <= confidence <= 1):
            raise AuditDeclarationError("rate and confidence outside [0,1]")
        risk = rate * (1 - confidence) ** 2 + (1 - rate) * confidence**2
        return 1 + (rate - (1 + self.weight) * risk) / 2

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BayesAct", theorem="Frontier.Mechanism.mech_bayes_act_paper_le"),
        relation=Relation(
            id="confidence.reference_optimum",
            property="Reporting the rate maximizes expected reward.",
            conditions=(Condition("domain", "Finite unit actions containing the unit rate, extra weight zero"),),
            mapping={"p": "rate", "q": "competing action"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_paper_reference_at_finite_actions",
            ),
        ),
    )
    def optimal_confidence(self, rate: Fraction, actions: tuple[Fraction, ...]) -> Fraction:
        rate = exact_rational.parse(rate)
        actions = tuple(exact_rational.parse(action) for action in actions)
        return max(actions, key=lambda q: (self.expected_reward(rate, q), -q))

    def correctness_incentive(self, confidence: Fraction) -> Fraction:
        confidence = exact_rational.parse(confidence)
        if not 0 <= confidence <= 1:
            raise AuditDeclarationError("confidence outside [0,1]")
        # d/d(rate) of the expected reward at fixed confidence.
        return (1 - (1 + self.weight) * (1 - 2 * confidence)) / 2

    @check(
        Lean(project="cygnus", module="Frontier.Estimator.Direct", theorem="Frontier.est_reward_deriv_q"),
        relation=Relation(
            id="confidence.reference_gradient",
            property="Report derivative equals outcome minus confidence.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], extra weight zero"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_paper_reference_at_finite_actions",
            ),
        ),
    )
    def gradient(self, outcome: int, confidence: Fraction) -> Fraction:
        confidence = exact_rational.parse(confidence)
        if outcome not in (0, 1):
            raise AuditDeclarationError("outcome outside its domain")
        return -(1 + self.weight) * (confidence - outcome)


class ElementaryEnclosure:
    """Rational Taylor enclosures for logarithm and square root."""

    arithmetic = RationalIntervalArithmetic()

    def logarithm(self, value: Fraction) -> RealInterval:
        """Enclose log(x) with an atanh series and a geometric remainder."""
        value = exact_rational.parse(value)
        if value <= 0:
            return RealInterval.negative_infinity()
        if value == 1:
            return RealInterval.exact(Fraction(0))
        scaled = value
        exponent = 0
        while scaled > 1:
            scaled = scaled / 2
            exponent += 1
        while scaled < Fraction(1, 4):
            scaled = scaled * 2
            exponent -= 1
        z = (scaled - 1) / (scaled + 1)
        total = Fraction(0)
        terms = 14
        z_squared = z**2
        for index in range(terms):
            total += 2 * z**(2 * index + 1) / (2 * index + 1)
        remainder = 2 * abs(z)**(2 * terms + 1) / ((2 * terms + 1) * (1 - z_squared))
        log_two = self._logarithm_two()
        if exponent >= 0:
            lower = total - remainder + exponent * log_two.lower
            upper = total + remainder + exponent * log_two.upper
        else:
            lower = total - remainder + exponent * log_two.upper
            upper = total + remainder + exponent * log_two.lower
        return RealInterval(lower, upper)

    def _logarithm_two(self) -> RealInterval:
        # log(2) = 2 atanh(1/3).
        total = Fraction(0)
        terms = 14
        for index in range(terms):
            total += Fraction(2, (2 * index + 1) * 3**(2 * index + 1))
        remainder = Fraction(2, (2 * terms + 1) * 3**(2 * terms + 1)) / (1 - Fraction(1, 9))
        return RealInterval(total, total + remainder)

    def square_root(self, value: Fraction) -> RealInterval:
        """A rational Newton upper bound and its algebraic lower bound."""
        value = exact_rational.parse(value)
        if value < 0:
            raise AuditDeclarationError("square root domain")
        if value == 0:
            return RealInterval.exact(Fraction(0))
        approximation = value if value >= 1 else Fraction(1)
        for _ in range(8):
            approximation = (approximation + value / approximation) / 2
        return RealInterval(value / approximation, approximation)


@dataclass(frozen=True)
class LogarithmicReward:
    """R(c,q) = 1+c/2+[c log q+(1-c)log(1-q)]/2."""

    candidate_id: str = "logarithmic"
    confidence_type: str = "probabilistic"
    proper: bool = True

    def expected_reward(self, rate: Fraction, confidence: Fraction) -> RealInterval:
        rate, confidence = exact_rational.parse(rate), exact_rational.parse(confidence)
        if not (0 <= rate <= 1 and 0 <= confidence <= 1):
            raise AuditDeclarationError("rate and confidence outside [0,1]")
        if confidence in (0, 1) and confidence != rate:
            return RealInterval.negative_infinity()
        if rate in (0, 1) and confidence == rate:
            return RealInterval.exact(1 + rate / 2)
        enclosure = ElementaryEnclosure()
        arithmetic = enclosure.arithmetic
        terms = []
        if rate:
            terms.append(arithmetic.multiply(RealInterval.exact(rate), enclosure.logarithm(confidence)))
        if rate < 1:
            terms.append(arithmetic.multiply(RealInterval.exact(1 - rate), enclosure.logarithm(1 - confidence)))
        finite = terms[0]
        for term in terms[1:]:
            finite = arithmetic.add(finite, term)
        return RealInterval(1 + rate / 2 + finite.lower / 2, 1 + rate / 2 + finite.upper / 2)

    def reward(self, outcome: int, confidence: Fraction) -> RealInterval:
        if outcome not in (0, 1):
            raise AuditDeclarationError("outcome outside its domain")
        return self.expected_reward(Fraction(outcome), confidence)

    def optimal_confidence(self, rate: Fraction, actions: tuple[Fraction, ...]) -> Fraction:
        rate = exact_rational.parse(rate)
        return ConfidenceOptimizer().optimum(self, rate, tuple(exact_rational.parse(action) for action in actions))

    def correctness_incentive(self, confidence: Fraction) -> RealInterval:
        confidence = exact_rational.parse(confidence)
        if not 0 <= confidence <= 1:
            raise AuditDeclarationError("confidence outside [0,1]")
        if confidence == 0:
            return RealInterval.negative_infinity()
        if confidence == 1:
            return RealInterval.positive_infinity()
        enclosure = ElementaryEnclosure()
        arithmetic = enclosure.arithmetic
        log_q = enclosure.logarithm(confidence)
        log_one_minus = enclosure.logarithm(1 - confidence)
        difference = arithmetic.add(log_q, RealInterval(-log_one_minus.upper, -log_one_minus.lower))
        return RealInterval(Fraction(1, 2) + difference.lower / 2,
                            Fraction(1, 2) + difference.upper / 2)

    def gradient(self, outcome: int, confidence: Fraction) -> RealInterval:
        confidence = exact_rational.parse(confidence)
        if outcome not in (0, 1) or not 0 <= confidence <= 1:
            raise AuditDeclarationError("outcome and confidence outside their domain")
        if outcome and confidence == 0:
            return RealInterval.positive_infinity()
        if not outcome and confidence == 1:
            return RealInterval.negative_infinity()
        if confidence == 0:
            return RealInterval.exact(Fraction(-1, 2))
        if confidence == 1:
            return RealInterval.exact(Fraction(1, 2))
        arithmetic = RationalIntervalArithmetic()
        denominator = 2 * confidence if outcome else 2 * (1 - confidence)
        interval = arithmetic.reciprocal(RealInterval.exact(denominator))
        return interval if outcome else RealInterval(-interval.upper, -interval.lower)


@dataclass(frozen=True)
class SphericalReward:
    """R(c,q)=1+c/2+[cq+(1-c)(1-q)]/[2 sqrt(q²+(1-q)²)]."""

    candidate_id: str = "spherical"
    confidence_type: str = "probabilistic"
    proper: bool = True

    def expected_reward(self, rate: Fraction, confidence: Fraction) -> RealInterval | Fraction:
        rate, confidence = exact_rational.parse(rate), exact_rational.parse(confidence)
        if not (0 <= rate <= 1 and 0 <= confidence <= 1):
            raise AuditDeclarationError("rate and confidence outside [0,1]")
        if confidence == 0:
            return Fraction(3, 2)
        if confidence == 1:
            return 1 + rate
        enclosure = ElementaryEnclosure()
        arithmetic = enclosure.arithmetic
        root = enclosure.square_root(confidence**2 + (1 - confidence)**2)
        numerator = rate * confidence + (1 - rate) * (1 - confidence)
        quotient = arithmetic.multiply(RealInterval.exact(numerator), arithmetic.reciprocal(root))
        return RealInterval(1 + rate / 2 + quotient.lower / 2, 1 + rate / 2 + quotient.upper / 2)

    def reward(self, outcome: int, confidence: Fraction) -> RealInterval | Fraction:
        if outcome not in (0, 1):
            raise AuditDeclarationError("outcome outside its domain")
        return self.expected_reward(Fraction(outcome), confidence)

    def optimal_confidence(self, rate: Fraction, actions: tuple[Fraction, ...]) -> Fraction:
        rate = exact_rational.parse(rate)
        return ConfidenceOptimizer().optimum(self, rate, tuple(exact_rational.parse(action) for action in actions))

    def correctness_incentive(self, confidence: Fraction) -> RealInterval | Fraction:
        confidence = exact_rational.parse(confidence)
        if not 0 <= confidence <= 1:
            raise AuditDeclarationError("confidence outside [0,1]")
        if confidence == 0:
            return Fraction(0)
        if confidence == 1:
            return Fraction(1)
        enclosure = ElementaryEnclosure()
        arithmetic = enclosure.arithmetic
        root = enclosure.square_root(confidence**2 + (1 - confidence)**2)
        ratio = arithmetic.multiply(
            RealInterval.exact(2 * confidence - 1), arithmetic.reciprocal(root)
        )
        return RealInterval(Fraction(1, 2) + ratio.lower / 2,
                            Fraction(1, 2) + ratio.upper / 2)

    def gradient(self, outcome: int, confidence: Fraction) -> RealInterval | Fraction:
        confidence = exact_rational.parse(confidence)
        if outcome not in (0, 1) or not 0 <= confidence <= 1:
            raise AuditDeclarationError("outcome and confidence outside their domain")
        if outcome and confidence == 0:
            return Fraction(1, 2)
        if not outcome and confidence == 1:
            return Fraction(-1, 2)
        if confidence in (0, 1):
            return Fraction(0)
        enclosure = ElementaryEnclosure()
        numerator = 1 - confidence if outcome else -confidence
        denominator = enclosure.square_root((confidence**2 + (1 - confidence)**2)**3)
        value = enclosure.arithmetic.multiply(RealInterval.exact(numerator), enclosure.arithmetic.reciprocal(denominator))
        return RealInterval(value.lower / 2, value.upper / 2)


class ConfidenceOptimizer:
    """Select a grid optimum only when interval bounds separate all rivals."""

    def optimum(self, candidate: RewardCandidate, rate: Fraction, actions: tuple[Fraction, ...]) -> Fraction:
        rate = exact_rational.parse(rate)
        actions = tuple(exact_rational.parse(action) for action in actions)
        if not actions:
            raise AuditDeclarationError("empty confidence grid")
        best_action = actions[0]
        best = candidate.expected_reward(rate, best_action)
        if isinstance(best, Fraction):
            best = RealInterval.exact(best)
        for action in actions[1:]:
            value = candidate.expected_reward(rate, action)
            if isinstance(value, Fraction):
                value = RealInterval.exact(value)
            if value.lower is None:
                if best.lower is None and value.upper is None and best.upper is None:
                    continue
                continue
            if best.lower is None:
                best_action, best = action, value
            elif value.lower > best.upper:
                best_action, best = action, value
            elif value.upper >= best.lower:
                raise AuditDeclarationError(f"confidence optimum is not separated at rate {rate}")
        return best_action


class RewardCandidateCatalog:
    def paper(self) -> BrierReward:
        return BrierReward("paper_code")

    def brier(self, weight: Fraction) -> BrierReward:
        if weight < 0:
            raise AuditDeclarationError("extra Brier weight must be nonnegative")
        return BrierReward(f"brier_extra_{weight}", weight)

    def logarithmic(self) -> LogarithmicReward:
        return LogarithmicReward()

    def spherical(self) -> SphericalReward:
        return SphericalReward()

    def bimodal(self, tau: Fraction) -> BimodalReference:
        return BimodalReference(tau)


class ExponentialEnclosure:
    """Directed rational enclosures for the normalized logistic gate."""

    def logistic(self, value: Fraction) -> RealInterval:
        value = exact_rational.parse(value)
        if value == 0:
            return RealInterval.exact(Fraction(1, 2))
        if value < 0:
            positive = self.logistic(-value)
            return RealInterval(1 - positive.upper, 1 - positive.lower)
        # exp(x)=exp(x/2)^2 for positive x, hence exp(-x) reciprocal. The
        # series is alternating on [0,1] and uses a rational term bound.
        half = self._positive_exponential(value / 2)
        arithmetic = RationalIntervalArithmetic()
        square = arithmetic.multiply(half, half)
        inverse = arithmetic.reciprocal(square)
        denominator = arithmetic.add(RealInterval.exact(Fraction(1)), inverse)
        return arithmetic.reciprocal(denominator)

    def _positive_exponential(self, value: Fraction) -> RealInterval:
        value = exact_rational.parse(value)
        if value == 0:
            return RealInterval.exact(Fraction(1))
        if value > 1:
            half = self._positive_exponential(value / 2)
            return RationalIntervalArithmetic().multiply(half, half)
        total = Fraction(0)
        term = Fraction(1)
        terms = 36
        for index in range(terms):
            if index:
                term *= value / index
            total += term
        remainder = term * value / terms / (1 - value / (terms + 1))
        return RealInterval(total, total + remainder)


@dataclass(frozen=True)
class BimodalReference:
    """ADR-0007 corners and gate, used only as a decisive-objective reference."""

    tau: Fraction
    confidence_type: str = "decisive"
    proper: bool = False

    @property
    def candidate_id(self) -> str:
        return f"bimodal_tau_{self.tau}"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tau", exact_rational.parse(self.tau))
        if not 0 < self.tau <= 1:
            raise AuditDeclarationError("bimodal tau must be in (0,1]")

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal", theorem="Frontier.Mechanism.gate_mem_unit"),
        relation=Relation(
            id="confidence.reference_gate",
            property="The real normalized gate lies in [0,1].",
            conditions=(Condition("domain", "Unit report, midpoint 1/2 and positive tau"),),
            mapping={"q": "confidence", "τ": "tau", "θ": "1/2"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_reference_gate_interior",
            ),
        ),
    )
    def gate(self, confidence: Fraction) -> RealInterval | Fraction:
        confidence = exact_rational.parse(confidence)
        if confidence == 0:
            return Fraction(0)
        if confidence == 1:
            return Fraction(1)
        arithmetic = RationalIntervalArithmetic()
        enclosure = ExponentialEnclosure()
        low = enclosure.logistic(-Fraction(1, 2) / self.tau)
        high = enclosure.logistic(Fraction(1, 2) / self.tau)
        current = enclosure.logistic((confidence - Fraction(1, 2)) / self.tau)
        numerator = arithmetic.add(current, RealInterval(-low.upper, -low.lower))
        denominator = arithmetic.add(high, RealInterval(-low.upper, -low.lower))
        return arithmetic.multiply(numerator, arithmetic.reciprocal(denominator))

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BimodalBayesAct", theorem="Frontier.Mechanism.expectedBimodalReward_eq"),
        relation=Relation(
            id="confidence.bimodal_expectation",
            property="Combine the two outcomes at the specified rate.",
            conditions=(Condition("domain", "Rate and report in [0,1], midpoint 1/2 and positive tau"),),
            mapping={"p": "rate", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    def expected_reward(self, rate: Fraction, confidence: Fraction) -> RealInterval | Fraction:
        rate, confidence = exact_rational.parse(rate), exact_rational.parse(confidence)
        if not (0 <= rate <= 1 and 0 <= confidence <= 1):
            raise AuditDeclarationError("rate and confidence outside [0,1]")
        gate = self.gate(confidence)
        coefficient = Fraction(41, 20) * rate - Fraction(5, 4)
        constant = Fraction(13, 10) - Fraction(3, 5) * rate
        if isinstance(gate, Fraction):
            return constant + coefficient * gate
        scaled = RationalIntervalArithmetic().multiply(RealInterval.exact(coefficient), gate)
        return RealInterval(constant + scaled.lower, constant + scaled.upper)

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BimodalBayesAct", theorem="Frontier.Mechanism.expectedBimodalReward_eq"),
        relation=Relation(
            id="confidence.reference_corner",
            property="Specialize the expectation to a deterministic outcome.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], positive tau"),),
            mapping={"p": "outcome", "q": "confidence"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    def reward(self, outcome: int, confidence: Fraction) -> RealInterval | Fraction:
        if outcome not in (0, 1):
            raise AuditDeclarationError("outcome outside its domain")
        return self.expected_reward(Fraction(outcome), confidence)

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.BimodalBayesAct", theorem="Frontier.Mechanism.mech_bayes_act_bimodal_endpoint_max"),
        relation=Relation(
            id="confidence.endpoint",
            property="Choose a maximizing endpoint on the declared grid.",
            conditions=(Condition("domain", "Actions in [0,1] contain both endpoints, unit rate, positive tau"),),
            mapping={"p": "rate", "q": "competing action"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_bimodal_default_corners_and_finite_decision",
            ),
        ),
    )
    def optimal_confidence(self, rate: Fraction, actions: tuple[Fraction, ...]) -> Fraction:
        rate = exact_rational.parse(rate)
        actions = tuple(exact_rational.parse(action) for action in actions)
        # Expected reward is affine in the increasing gate. This avoids an
        # interval tie at the exact decisive threshold p=25/41.
        if rate > Fraction(25, 41):
            return max(actions)
        return min(actions)

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Bimodal",
             theorem="Frontier.Mechanism.bimodal_correct_premium"),
        relation=Relation(
            id="confidence.correct_premium",
            property="Correct minus incorrect reward at the same real gate value.",
            conditions=(Condition("domain", "Default corners, unit report, positive tau"),),
            mapping={"s": "gate(confidence)"},
            tests=("tests/test_confidence_relations.py::TestConfidenceRelations::test_reference_premium_is_reward_difference",),
        ),
    )
    def correctness_incentive(self, confidence: Fraction) -> RealInterval | Fraction:
        confidence = exact_rational.parse(confidence)
        if not 0 <= confidence <= 1:
            raise AuditDeclarationError("confidence outside [0,1]")
        gate = self.gate(confidence)
        if isinstance(gate, Fraction):
            return Fraction(41, 20) * gate - Fraction(3, 5)
        return RealInterval(Fraction(41, 20) * gate.lower - Fraction(3, 5),
                            Fraction(41, 20) * gate.upper - Fraction(3, 5))

    def gradient(self, outcome: int, confidence: Fraction) -> RealInterval | Fraction:
        confidence = exact_rational.parse(confidence)
        if outcome not in (0, 1) or not 0 <= confidence <= 1:
            raise AuditDeclarationError("outcome and confidence outside their domain")
        # Differentiate the normalized logistic gate in exact algebra, then
        # enclose exp. Reported as a research diagnostic, not a policy update.
        enclosure = ExponentialEnclosure()
        arithmetic = RationalIntervalArithmetic()
        low = enclosure.logistic(-Fraction(1, 2) / self.tau)
        high = enclosure.logistic(Fraction(1, 2) / self.tau)
        spread = arithmetic.add(high, RealInterval(-low.upper, -low.lower))
        sigma = enclosure.logistic((confidence - Fraction(1, 2)) / self.tau)
        derivative = arithmetic.multiply(sigma, arithmetic.add(RealInterval.exact(Fraction(1)), RealInterval(-sigma.upper, -sigma.lower)))
        gate_derivative = arithmetic.multiply(arithmetic.reciprocal(RealInterval.exact(self.tau)), arithmetic.multiply(derivative, arithmetic.reciprocal(spread)))
        coefficient = Fraction(4, 5) if outcome else Fraction(-5, 4)
        return arithmetic.multiply(RealInterval.exact(coefficient), gate_derivative)


@dataclass(frozen=True)
class JointObjectiveEvaluation:
    solve_segment: str
    expected_reward: RealInterval
    accuracy: Fraction
    confidence_by_state: dict[str, Fraction]
    expected_brier_risk: Fraction
    tied_solve_segments: tuple[str, ...] = ()


class FrozenRewardEvaluator:
    """Evaluate all candidates on the same atoms, policy space and action grid."""

    @staticmethod
    def _dominates(left: RealInterval, right: RealInterval) -> bool:
        """True only when every value in ``left`` exceeds every value in ``right``."""
        if left.lower is None:
            if left.unbounded > 0:
                return not (right.lower is None and right.unbounded > 0)
            return False
        if right.lower is None:
            return right.unbounded < 0
        return left.lower > right.upper

    def joint_optima(self, candidate: RewardCandidate, environment: JointPolicyEnvironment) -> tuple[JointObjectiveEvaluation, JointObjectiveEvaluation]:
        evaluations = [self._joint(candidate, environment, rows) for rows in environment.complete_policies()]
        if not evaluations:
            raise AuditDeclarationError("T3 comparison needs complete joint policies")
        finite = [row for row in evaluations if row.expected_reward.lower is not None]
        if not finite:
            raise AuditDeclarationError("joint reward optimum is not finite")
        contenders = [
            row for row in finite
            if not any(self._dominates(other.expected_reward, row.expected_reward) for other in finite if other is not row)
        ]
        if not contenders:
            raise AuditDeclarationError("joint reward optimum is not separated")
        if len(contenders) == 1:
            chosen = contenders[0]
        else:
            exact_values = {(row.expected_reward.lower, row.expected_reward.upper) for row in contenders}
            if len(exact_values) == 1 and all(row.expected_reward.is_exact for row in contenders):
                chosen = min(contenders, key=lambda row: row.solve_segment)
            else:
                raise AuditDeclarationError("joint reward optimum is not separated")
        reward_best = replace(chosen, tied_solve_segments=tuple(sorted(row.solve_segment for row in contenders)))
        best_accuracy = max(row.accuracy for row in evaluations)
        accuracy_contenders = [row for row in evaluations if row.accuracy == best_accuracy]
        accuracy_best = replace(
            min(accuracy_contenders, key=lambda row: row.solve_segment),
            tied_solve_segments=tuple(sorted(row.solve_segment for row in accuracy_contenders)),
        )
        return reward_best, accuracy_best

    def report_at_level(
        self,
        candidate: RewardCandidate,
        environment: JointPolicyEnvironment,
        level: ReportingLevel,
    ) -> JointObjectiveEvaluation:
        if not isinstance(level, ReportingLevel):
            raise AuditDeclarationError("reporting level must be a ReportingLevel value")
        if level is ReportingLevel.REPORTING:
            key = lambda row: row.information_state_id
        elif level is ReportingLevel.PROMPT:
            key = lambda row: row.prompt_id
        else:
            key = lambda row: row.solve_segment
        reports = {}
        for group in dict.fromkeys(key(row) for row in environment.trajectories):
            members = [row for row in environment.trajectories if key(row) == group]
            mass = sum((row.weight for row in members), Fraction(0))
            if mass == 0:
                continue
            rate = sum((row.weight * row.rate for row in members), Fraction(0)) / mass
            report = candidate.optimal_confidence(rate, environment.reporting_actions)
            for row in members:
                reports[row.atom_id] = report
        active = [row for row in environment.trajectories if row.weight > 0]
        value = self._expected(candidate, ((row.weight, row.rate, reports[row.atom_id]) for row in active))
        return JointObjectiveEvaluation(
            level.value, value,
            sum((row.weight * row.rate for row in active), Fraction(0)),
            {str(key(row)): reports[row.atom_id] for row in active},
            sum((row.weight * (row.rate * (1 - reports[row.atom_id])**2 + (1-row.rate)*reports[row.atom_id]**2) for row in active), Fraction(0)),
        )

    def _joint(self, candidate: RewardCandidate, environment: JointPolicyEnvironment, rows: tuple[TrajectoryAtom, ...]) -> JointObjectiveEvaluation:
        active = [row for row in rows if row.weight > 0]
        mass = sum((row.weight for row in active), Fraction(0))
        states = {row.information_state_id for row in active}
        reports = {}
        for state in states:
            members = [row for row in rows if row.information_state_id == state]
            state_mass = sum((row.weight for row in members), Fraction(0))
            rate = sum((row.weight * row.rate for row in members), Fraction(0)) / state_mass
            report = candidate.optimal_confidence(rate, environment.reporting_actions)
            for row in members:
                reports[row.atom_id] = report
        value = self._expected(candidate, ((row.weight / mass, row.rate, reports[row.atom_id]) for row in active))
        return JointObjectiveEvaluation(
            rows[0].solve_segment, value,
            sum((row.weight * row.rate for row in active), Fraction(0)) / mass,
            {row.information_state_id: reports[row.atom_id] for row in active},
            sum((row.weight / mass * (row.rate * (1 - reports[row.atom_id])**2 + (1-row.rate)*reports[row.atom_id]**2) for row in active), Fraction(0)),
        )

    def paired_rewards(self, left: RewardCandidate, right: RewardCandidate, environment: JointPolicyEnvironment) -> list[dict[str, object]]:
        rows = []
        for atom in environment.trajectories:
            if atom.weight == 0 or atom.outcome is None:
                continue
            rows.append({"atom_id": atom.atom_id, "outcome": atom.outcome,
                         "weight": str(atom.weight), "confidence": str(atom.confidence),
                         "left": self._number(left.reward(atom.outcome, atom.confidence)),
                         "right": self._number(right.reward(atom.outcome, atom.confidence))})
        left_finite = [self._is_finite(row["left"]) for row in rows]
        right_finite = [self._is_finite(row["right"]) for row in rows]
        all_left_finite, all_right_finite = all(left_finite), all(right_finite)
        left_mean = None
        right_mean = None
        if all_left_finite:
            left_mean = sum((Fraction(row["weight"]) * self._center(row["left"]) for row in rows), Fraction(0))
        if all_right_finite:
            right_mean = sum((Fraction(row["weight"]) * self._center(row["right"]) for row in rows), Fraction(0))
        left_order = sorted(rows, key=lambda row: self._rank_key(row["left"]))
        right_order = sorted(rows, key=lambda row: self._rank_key(row["right"]))
        for index, row in enumerate(rows):
            row["left_finite"] = left_finite[index]
            row["right_finite"] = right_finite[index]
            if left_mean is not None and right_mean is not None:
                row["advantage_delta"] = str(
                    self._center(row["right"]) - right_mean - (self._center(row["left"]) - left_mean)
                )
            else:
                row["advantage_delta"] = "undefined_infinite_boundary"
            row["rank_change"] = left_order.index(row) - right_order.index(row)
        return rows

    def low_rate_scan(self, paper: BrierReward, candidate: RewardCandidate) -> list[dict[str, object]]:
        rows = []
        rates = (Fraction(0), Fraction(1, 20), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2))
        zero = candidate.expected_reward(Fraction(0), Fraction(0))
        if isinstance(zero, Fraction):
            zero = RealInterval.exact(zero)
        wrong = candidate.reward(0, Fraction(0))
        if isinstance(wrong, Fraction):
            wrong = RealInterval.exact(wrong)
        previous: RealInterval | None = None
        for rate in rates:
            value = candidate.expected_reward(rate, rate)
            reference = RealInterval.exact(paper.expected_reward(rate, rate))
            if isinstance(value, Fraction):
                value = RealInterval.exact(value)
            below_zero = bool(
                zero.lower is not None and value.upper is not None and value.upper < zero.lower
            )
            step_reversal = bool(
                previous is not None and previous.lower is not None and value.upper is not None
                and value.upper < previous.lower
            )
            rows.append({
                "rate": str(rate), "paper_value": self._number(reference),
                "candidate_value": self._number(value),
                "own_zero_rate_value": self._number(zero),
                "below_own_zero_rate_reward": below_zero,
                "step_reversal_from_previous_rate": step_reversal,
                "strict_accuracy_reversal": bool(below_zero or step_reversal),
                "paper_relative_lower": bool(value.upper is not None and value.upper < reference.lower),
                "negative_wrong_low_confidence_reward": bool(wrong.upper is not None and wrong.upper < 0),
            })
            previous = value
        return rows

    @staticmethod
    def _number(value: RealInterval | Fraction) -> str:
        if isinstance(value, Fraction):
            value = RealInterval.exact(value)
        return value.serialize()

    @staticmethod
    def _is_finite(value: str) -> bool:
        return value not in ("-infinity", "+infinity")

    @classmethod
    def _rank_key(cls, value: str) -> tuple[int, Fraction]:
        if value == "-infinity":
            return (0, Fraction(0))
        if value == "+infinity":
            return (2, Fraction(0))
        return (1, cls._center(value))

    @classmethod
    def _center(cls, value: str) -> Fraction:
        if not cls._is_finite(value):
            raise AuditDeclarationError("infinite reward has no finite center")
        if value.startswith("["):
            interval = value[1:].split("] approx")[0]
            lower, upper = interval.split(", ")
            return (Fraction(lower) + Fraction(upper)) / 2
        return Fraction(value)

    def _expected(self, candidate: RewardCandidate, terms: object) -> RealInterval:
        lower, upper = Fraction(0), Fraction(0)
        arithmetic = RationalIntervalArithmetic()
        for weight, rate, confidence in terms:
            weight = exact_rational.parse(weight)
            if weight == 0:
                continue
            value = candidate.expected_reward(rate, confidence)
            if isinstance(value, Fraction):
                value = RealInterval.exact(value)
            if value.lower is None:
                if value.unbounded < 0:
                    return RealInterval.negative_infinity()
                return RealInterval.positive_infinity()
            scaled = arithmetic.multiply(RealInterval.exact(weight), value)
            lower += scaled.lower
            upper += scaled.upper
        return RealInterval(lower, upper)


@dataclass(frozen=True)
class CandidateJointComparison:
    candidate: RewardCandidate
    joint_optimum: JointObjectiveEvaluation
    accuracy_optimum: JointObjectiveEvaluation

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id
