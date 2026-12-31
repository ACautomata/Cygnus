"""The reward entry: turn rollout records and a scorer into rewards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.calibration import CalibrationReport, Calibrator
from cygnus.reward.model import (
    ConfidenceSource,
    Diagnostic,
    ParseStatus,
    RewardConfig,
    RewardShapeKind,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.policy import (
    DomainPolicy,
    DomainPolicyCatalog,
    OutcomePolicy,
    RubricPolicy,
)
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    RewardFormula,
)
from cygnus.reward.scorer import ReaskRequest, Scorer
from cygnus.reward.shape import RewardShape, RewardShapeSelector


@dataclass(frozen=True)
class RolloutReward:
    reward: float
    diagnostic: Diagnostic


@dataclass(frozen=True)
class BatchResult:
    entries: tuple[RolloutReward, ...]
    calibration: CalibrationReport


class RewardEntry:
    """Score a batch of rollouts and aggregate the calibration report.

    Confidence is acquired by the configured source. Scoring-segment parse
    failures are re-asked once, then imputed from the mean of valid
    confidences in the same group (0.5 when the group has none).
    """

    @classmethod
    def create(
        cls,
        scorer: Scorer,
        config: RewardConfig,
        policy: DomainPolicy | None = None,
    ) -> RewardEntry:
        """Build an entry with the domain's rubric and outcome policy."""
        resolved = policy or DomainPolicyCatalog().for_domain(config.domain)
        confidence_parser = ConfidenceParser()
        return cls(
            scorer=scorer,
            config=config,
            rubric=resolved.rubric,
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=resolved.outcome_judge,
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )

    def __init__(
        self,
        scorer: Scorer,
        config: RewardConfig,
        rubric: RubricPolicy,
        confidence_parser: ConfidenceParser,
        format_rule: FormatRule,
        answer_extractor: AnswerExtractor,
        outcome_judge: OutcomePolicy,
        reward_formula: RewardFormula,
        calibrator: Calibrator,
        shape_selector: RewardShapeSelector | None = None,
    ) -> None:
        self.scorer = scorer
        self.config = config
        self.rubric = rubric
        self.confidence_parser = confidence_parser
        self.format_rule = format_rule
        self.answer_extractor = answer_extractor
        self.outcome_judge = outcome_judge
        self.reward_formula = reward_formula
        selector = shape_selector or RewardShapeSelector()
        self.shape: RewardShape = selector.select(config, reward_formula)
        self.calibrator = calibrator

    def score_batch(self, records: Sequence[RolloutRecord]) -> BatchResult:
        """Score one batch; the output order matches the input order."""
        records = list(records)
        confidences: list[float | None] = []
        statuses: list[ParseStatus] = []

        for record in records:
            confidence, status = self._confidence_for(record)
            confidences.append(confidence)
            statuses.append(status)

        if self.config.confidence_source is ConfidenceSource.SCORING_SEGMENT:
            self._impute_failed_groups(records, confidences)

        entries = [
            self._reward_for(record, confidence, status)
            for record, confidence, status in zip(records, confidences, statuses)
        ]
        return BatchResult(
            entries=tuple(entries),
            calibration=self.calibrator.report(
                [entry.diagnostic.confidence for entry in entries],
                [entry.diagnostic.outcome for entry in entries],
            ),
        )

    def _confidence_for(
        self, record: RolloutRecord
    ) -> tuple[float | None, ParseStatus]:
        source = self.config.confidence_source
        if source is ConfidenceSource.SCORING_SEGMENT:
            return self._confidence_from_scoring_segment(record)
        if source is ConfidenceSource.ROLLOUT_TAG:
            return self._confidence_from_rollout_tag(record)
        return None, ParseStatus.NOT_APPLICABLE

    def _confidence_from_scoring_segment(
        self, record: RolloutRecord
    ) -> tuple[float | None, ParseStatus]:
        request = self.rubric.scoring_request(record)
        response = self.scorer.score(request)
        confidence = self.confidence_parser.parse(response)
        if confidence is not None:
            return confidence, ParseStatus.SUCCESS

        reask_request = ReaskRequest(
            record=record,
            previous_response=response,
            prompt=self.confidence_parser.REASK_PROMPT,
        )
        reask_response = self.scorer.reask(reask_request)
        confidence = self.confidence_parser.parse_reask(reask_response)
        if confidence is not None:
            return confidence, ParseStatus.REASKED_SUCCESS

        return None, ParseStatus.IMPUTED

    def _confidence_from_rollout_tag(
        self, record: RolloutRecord
    ) -> tuple[float | None, ParseStatus]:
        confidence = self.confidence_parser.parse(record.solve_segment)
        if confidence is None:
            return None, ParseStatus.FAILED
        return confidence, ParseStatus.SUCCESS

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.group_fill",
            property="Fill only failed positions from the same group.",
            conditions=(Condition("domain", "At least one valid confidence in the group"),),
            mapping={"x :: xs": "valid confidences for group_id"},
            tests=(
                "tests/reward/test_entry.py::TestRewardEntry::test_imputation_uses_the_group_mean_of_valid_confidences",
            ),
        ),
    )
    def _impute_failed_groups(
        self,
        records: Sequence[RolloutRecord],
        confidences: list[float | None],
    ) -> None:
        groups_with_failures = {
            record.group_id
            for record, confidence in zip(records, confidences)
            if confidence is None
        }
        for group_id in groups_with_failures:
            indices = [
                index
                for index, record in enumerate(records)
                if record.group_id == group_id
            ]
            filled = self.confidence_parser.impute(
                [confidences[index] for index in indices]
            )
            for index, value in zip(indices, filled):
                if confidences[index] is None:
                    confidences[index] = value

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.mech_imputed_reward_ge_half"),
        relation=Relation(
            id="confidence.imputed_floor",
            property="Imputed paper reward is at least one half.",
            conditions=(Condition("domain", "Binary outcome, confidence in [0,1], valid format, paper weight 1/2, default 1/2"),),
            mapping={"vals": "valid group confidences", "c": "verified outcome"},
            tests=(
                "tests/reward/test_entry.py::TestRewardEntry::test_imputation_uses_the_group_mean_of_valid_confidences",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.mech_reward_eq_zero_of_format_invalid"),
        relation=Relation(
            id="confidence.format_zero",
            property="Invalid format zeroes paper reward.",
            conditions=(Condition("domain", "Paper arm and failed format rule"),),
            mapping={"c": "outcome", "q": "confidence"},
            tests=(
                "tests/reward/test_entry.py::TestRewardEntry::test_format_failure_zeroes_the_whole_reward",
            ),
        ),
    )
    def _reward_for(
        self,
        record: RolloutRecord,
        confidence: float | None,
        status: ParseStatus,
    ) -> RolloutReward:
        format_valid = self.format_rule.accepts(
            record.solve_segment, self.config.format_variant
        )
        if format_valid:
            answer = self.answer_extractor.last_answer(record.solve_segment)
            outcome = int(
                answer is not None
                and self.outcome_judge.is_correct(record.gold_answer, answer)
            )
        else:
            outcome = 0

        composition = self.shape.compose(format_valid, outcome, confidence)
        diagnostic = Diagnostic(
            rollout_id=record.rollout_id,
            format=int(format_valid),
            outcome=outcome,
            confidence=confidence,
            parse_status=status,
            brier_term=composition.brier_term,
            reward_shape=self.shape.name,
            gate=composition.gate,
            shape_term=composition.shape_term,
            # Read from this entry's own config, not the environment: an entry
            # built with an explicit tau must record the tau it used.
            reward_tau=(
                self.config.reward_tau
                if self.config.reward_shape is RewardShapeKind.BIMODAL
                else None
            ),
        )
        return RolloutReward(reward=composition.reward, diagnostic=diagnostic)
