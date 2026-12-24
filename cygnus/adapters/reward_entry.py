"""Build the reward entry and resolve its explicit or environment config."""

from __future__ import annotations

import os
from typing import Any

from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    MAX_REWARD_TAU,
    ConfidenceSource,
    RewardConfig,
    RewardDomain,
    RewardShapeKind,
)
from cygnus.reward.policy import DomainPolicy, DomainPolicyCatalog, OutcomePolicy
from cygnus.reward.rules import NormalizedExactMatchJudge, OutcomeJudge
from cygnus.reward.scorer import ReaskRequest, Scorer


class AbsentScorer:
    """Null scorer used when the confidence source needs no model call."""

    def score(self, request: Any) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )

    def reask(self, request: ReaskRequest) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )


class RecordedReplayPolicy:
    """Resolve the domain policy for recorded replay from an entry factory.

    Production ``RewardEntryFactory`` supplies the same policy instance it
    uses for scoring segments. Config-only factory doubles that expose only
    ``config()`` fall back to the kernel catalog for ``config.domain``.
    """

    def for_factory(
        self, entry_factory: Any, config: RewardConfig
    ) -> DomainPolicy:
        resolver = getattr(entry_factory, "policy", None)
        if callable(resolver):
            return resolver(domain=config.domain)
        return DomainPolicyCatalog().for_domain(config.domain)


class RewardEntryFactory:
    """Assemble the kernel entry and domain policy for one run.

    The reward shape follows the ``CYGNUS_CONFIDENCE_SOURCE`` convention:
    ``CYGNUS_REWARD_SHAPE`` selects ``paper`` (default) or ``bimodal``, and
    ``CYGNUS_REWARD_TAU`` sets the bimodal gate width (default ``0.2``).
    ``CYGNUS_REWARD_DOMAIN`` selects the domain rubric and outcome policy
    (default ``math``). An unreadable value raises instead of silently falling
    back, so a mistyped experiment configuration cannot contaminate a run.
    Explicit arguments, or constructor values, take precedence over the
    environment and exist for tests and callers that know the configuration.
    """

    DEFAULT_SHAPE = RewardShapeKind.PAPER.value
    DEFAULT_TAU = "0.2"
    DEFAULT_DOMAIN = RewardDomain.MATH.value
    MATH_OUTCOME_JUDGE = "math-verify"
    EXACT_OUTCOME_JUDGE = "normalized_exact_match"

    def __init__(
        self,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
        domain: RewardDomain | str | None = None,
        outcome_judge: OutcomePolicy | str | None = None,
        policy_catalog: DomainPolicyCatalog | None = None,
    ) -> None:
        # Explicit constructor values let an offline tool (the health replay)
        # name the shape, tau, and domain it audits without rewriting the
        # environment.
        self.default_shape = shape
        self.default_tau = tau
        self.default_domain = (
            self._domain(domain) if domain is not None else None
        )
        self.default_outcome_judge = (
            self._outcome_judge(outcome_judge)
            if outcome_judge is not None
            else None
        )
        self.policy_catalog = policy_catalog or DomainPolicyCatalog()

    def config(
        self,
        source: ConfidenceSource,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
        domain: RewardDomain | str | None = None,
    ) -> RewardConfig:
        """Resolve the reward config for one confidence source."""
        return RewardConfig(
            source,
            reward_shape=self._shape(shape),
            reward_tau=self._tau(tau),
            domain=self.domain(domain),
        )

    def create(
        self,
        source: ConfidenceSource,
        scorer: Scorer | None = None,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
        domain: RewardDomain | str | None = None,
        policy: DomainPolicy | None = None,
    ) -> RewardEntry:
        resolved_domain = self.domain(domain)
        return RewardEntry.create(
            scorer or AbsentScorer(),
            self.config(source, shape=shape, tau=tau, domain=resolved_domain),
            policy=policy or self.policy(domain=resolved_domain),
        )

    def domain(self, explicit: RewardDomain | str | None = None) -> RewardDomain:
        """Return the domain an unparameterized call would use."""
        return self._domain(explicit)

    def policy(
        self,
        domain: RewardDomain | str | None = None,
        outcome_judge: OutcomePolicy | str | None = None,
    ) -> DomainPolicy:
        """Return the domain's rubric and outcome policy from one place."""
        resolved = self.policy_catalog.for_domain(self._domain(domain))
        judge = (
            self._outcome_judge(outcome_judge)
            or self.default_outcome_judge
        )
        if judge is None or judge == self.MATH_OUTCOME_JUDGE:
            return resolved
        return DomainPolicy(
            rubric=resolved.rubric,
            outcome_judge=judge,
        )

    def configured_shape(self) -> RewardShapeKind:
        """Return the shape an unparameterized ``create`` call would use."""
        return self._shape(None)

    def configured_tau(self) -> float:
        """Return the tau an unparameterized ``create`` call would use."""
        return self._tau(None)

    def _domain(
        self, explicit: RewardDomain | str | None
    ) -> RewardDomain:
        if explicit is not None:
            raw = explicit
        elif self.default_domain is not None:
            raw = self.default_domain
        else:
            raw = os.environ.get("CYGNUS_REWARD_DOMAIN", self.DEFAULT_DOMAIN)
        try:
            return RewardDomain(raw)
        except ValueError as error:
            supported = ", ".join(repr(item.value) for item in RewardDomain)
            raise ValueError(
                f"unknown reward domain {raw!r}; expected one of {supported}"
            ) from error

    def _outcome_judge(
        self, explicit: OutcomePolicy | str | None
    ) -> OutcomePolicy | None:
        if explicit is None or not isinstance(explicit, str):
            return explicit
        if explicit == self.MATH_OUTCOME_JUDGE:
            return OutcomeJudge()
        if explicit == self.EXACT_OUTCOME_JUDGE:
            return NormalizedExactMatchJudge()
        raise ValueError(
            f"unknown outcome judge type {explicit!r}; expected one of "
            f"{self.MATH_OUTCOME_JUDGE!r}, {self.EXACT_OUTCOME_JUDGE!r}"
        )

    def _shape(
        self, explicit: RewardShapeKind | str | None
    ) -> RewardShapeKind:
        if explicit is not None:
            raw = explicit
        elif self.default_shape is not None:
            raw = self.default_shape
        else:
            raw = os.environ.get("CYGNUS_REWARD_SHAPE", self.DEFAULT_SHAPE)
        try:
            return RewardShapeKind(raw)
        except ValueError as error:
            raise ValueError(
                "CYGNUS_REWARD_SHAPE must be 'paper' or 'bimodal', "
                f"got {raw!r}"
            ) from error

    def _tau(self, explicit: float | str | None) -> float:
        if explicit is not None:
            raw = explicit
        elif self.default_tau is not None:
            raw = self.default_tau
        else:
            raw = os.environ.get("CYGNUS_REWARD_TAU", self.DEFAULT_TAU)
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"CYGNUS_REWARD_TAU must be a number, got {raw!r}"
            ) from error
        if not 0.0 < value <= MAX_REWARD_TAU:
            raise ValueError(
                "CYGNUS_REWARD_TAU must be a finite width in "
                f"(0, {MAX_REWARD_TAU}], got {raw!r}"
            )
        return value
