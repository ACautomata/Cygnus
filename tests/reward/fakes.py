from cygnus.reward.rubric import ScoringRequest
from cygnus.reward.scorer import ReaskRequest


class ForbiddenMathVerification(BaseException):
    """Raised when the QA production path touches math verification."""


class ForbiddenMathVerify:
    """math-verify double that records and rejects every call."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        raise ForbiddenMathVerification(
            "QA production path must not call math-verify"
        )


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
