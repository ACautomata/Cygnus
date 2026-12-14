"""Score rollout records from AgentLoop-recorded scoring segments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import BatchResult, RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.scorer import ReaskRequest


class RolloutScoreRecording:
    """Scoring-segment facts recorded by the AgentLoop for one rollout.

    This is a plain class, not a dataclass, so it stays usable when
    re-exported through verl's custom module loader.
    """

    def __init__(
        self,
        score_text: str = "",
        reask_text: str = "",
        parse_status: str = "missing",
        scoring_elapsed_s: float = 0.0,
        solve_generate_s: float = 0.0,
        scoring_generate_s: float = 0.0,
        reask_generate_s: float = 0.0,
        scoring_prompt_tokens: int = 0,
        scoring_completion_tokens: int = 0,
    ) -> None:
        self.score_text = score_text
        self.reask_text = reask_text
        self.parse_status = parse_status
        self.scoring_elapsed_s = scoring_elapsed_s
        self.solve_generate_s = solve_generate_s
        self.scoring_generate_s = scoring_generate_s
        self.reask_generate_s = reask_generate_s
        self.scoring_prompt_tokens = scoring_prompt_tokens
        self.scoring_completion_tokens = scoring_completion_tokens


class RecordedScorer:
    """Kernel ``Scorer`` backed by the AgentLoop's recorded scoring texts."""

    def __init__(
        self, recordings: Mapping[str, RolloutScoreRecording]
    ) -> None:
        self.recordings = dict(recordings)

    def score(self, request: Any) -> str:
        return self._recording(request.record.rollout_id).score_text

    def reask(self, request: ReaskRequest) -> str:
        return self._recording(request.record.rollout_id).reask_text

    def _recording(self, rollout_id: str) -> RolloutScoreRecording:
        return self.recordings.get(rollout_id, RolloutScoreRecording())


class RecordedBatchScoring:
    """Replay recorded scoring segments for one batch of rollout records.

    The configuration is explicit: this module never reads the reward shape
    or tau environment variables, so replay and tau scans stay auditable.
    """

    def __init__(self, config: RewardConfig) -> None:
        if config.confidence_source is not ConfidenceSource.SCORING_SEGMENT:
            raise ValueError(
                "RecordedBatchScoring requires confidence_source="
                f"{ConfidenceSource.SCORING_SEGMENT.value!r}, "
                f"got {config.confidence_source.value!r}"
            )
        self.config = config

    def score(
        self,
        records: Sequence[RolloutRecord],
        recordings: Mapping[str, RolloutScoreRecording],
    ) -> BatchResult:
        confidence_parser = ConfidenceParser()
        entry = RewardEntry(
            scorer=RecordedScorer(recordings),
            config=self.config,
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )
        return entry.score_batch(records)
