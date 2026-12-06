from cygnus.reward.rubric import ScoringRequest
from cygnus.reward.scorer import ReaskRequest


class FakeScorer:
    """Scripted scorer at the reward-entry boundary."""

    def __init__(self, scores=None, reasks=None):
        self.scores = dict(scores or {})
        self.reasks = dict(reasks or {})
        self.score_requests: list[ScoringRequest] = []
        self.reask_requests: list[ReaskRequest] = []

    def score(self, request: ScoringRequest) -> str:
        self.score_requests.append(request)
        return self.scores.get(request.record.rollout_id, "")

    def reask(self, request: ReaskRequest) -> str:
        self.reask_requests.append(request)
        return self.reasks.get(request.record.rollout_id, "")
