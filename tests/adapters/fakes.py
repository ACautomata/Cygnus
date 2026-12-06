from cygnus.adapters.data import DatasetSpec, EvalExample
from cygnus.adapters.generator import GenerationRequest, GenerationResponse


class ScriptedGenerator:
    """Generator double that replays scripted responses and records requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("ScriptedGenerator ran out of responses")
        return GenerationResponse(text=self.responses.pop(0))


class StaticDatasetLoader:
    """Dataset loader double that returns fixed examples per dataset name."""

    def __init__(self, examples):
        self.examples = examples
        self.requests: list[tuple[DatasetSpec, int | None]] = []

    def load(self, spec: DatasetSpec, limit: int | None = None):
        self.requests.append((spec, limit))
        examples = self.examples.get(spec.name, [])
        if limit is not None:
            examples = examples[:limit]
        return list(examples)


class ExampleDatasets:
    """Builds eval examples used by adapter tests."""

    def make(self, example_id="e1", question="What is 3 + 4?", gold_answer="7"):
        return EvalExample(
            example_id=example_id,
            question=question,
            gold_answer=gold_answer,
        )
