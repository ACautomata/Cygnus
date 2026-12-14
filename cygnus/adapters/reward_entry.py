"""Build the reward entry and resolve its explicit or environment config."""

from __future__ import annotations

import os
from typing import Any

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RewardEntry
from cygnus.reward.model import (
    MAX_REWARD_TAU,
    ConfidenceSource,
    RewardConfig,
    RewardShapeKind,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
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


class RewardEntryFactory:
    """Builds the kernel entry for one confidence source.

    The reward shape follows the ``CYGNUS_CONFIDENCE_SOURCE`` convention:
    ``CYGNUS_REWARD_SHAPE`` selects ``paper`` (default) or ``bimodal``, and
    ``CYGNUS_REWARD_TAU`` sets the bimodal gate width (default ``0.2``). An
    unreadable value raises instead of silently falling back, so a mistyped
    experiment configuration cannot contaminate a run. Explicit arguments,
    or constructor values, take precedence over the environment and exist for
    tests and callers that know the shape.
    """

    DEFAULT_SHAPE = RewardShapeKind.PAPER.value
    DEFAULT_TAU = "0.2"

    def __init__(
        self,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
    ) -> None:
        # Explicit constructor values let an offline tool (the health replay)
        # name the shape and tau it audits without rewriting the environment.
        self.default_shape = shape
        self.default_tau = tau

    def config(
        self,
        source: ConfidenceSource,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
    ) -> RewardConfig:
        """Resolve the reward config for one confidence source."""
        return RewardConfig(
            source,
            reward_shape=self._shape(shape),
            reward_tau=self._tau(tau),
        )

    def create(
        self,
        source: ConfidenceSource,
        scorer: Scorer | None = None,
        shape: RewardShapeKind | str | None = None,
        tau: float | str | None = None,
    ) -> RewardEntry:
        confidence_parser = ConfidenceParser()
        return RewardEntry(
            scorer=scorer or AbsentScorer(),
            config=self.config(source, shape=shape, tau=tau),
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )

    def configured_shape(self) -> RewardShapeKind:
        """Return the shape an unparameterized ``create`` call would use."""
        return self._shape(None)

    def configured_tau(self) -> float:
        """Return the tau an unparameterized ``create`` call would use."""
        return self._tau(None)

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
