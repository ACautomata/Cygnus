"""A deterministic scorer backed by a JSON script, for the CLI demo."""

from __future__ import annotations

from cygnus.reward.rubric import ScoringRequest
from cygnus.reward.scorer import ReaskRequest


class ScriptedScorer:
    """A deterministic scorer backed by a JSON script.

    The script maps ``rollout_id`` to ``{"score": ..., "reask": ...}``.
    Missing entries produce an empty response, which exercises imputation.
    """

    def __init__(self, script: dict[str, dict[str, str]]) -> None:
        self.script = script

    def score(self, request: ScoringRequest) -> str:
        return self.script.get(request.record.rollout_id, {}).get("score", "")

    def reask(self, request: ReaskRequest) -> str:
        return self.script.get(request.record.rollout_id, {}).get("reask", "")
