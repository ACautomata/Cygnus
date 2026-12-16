from pathlib import Path

from cygnus.adapters.data import DatasetSpec, EvalExample
from cygnus.adapters.generator import GenerationRequest, GenerationResponse


class RecordingParquetWriter:
    """Parquet writer double that records rows and target paths."""

    def __init__(self):
        self.calls = []

    def write(self, rows, path):
        self.calls.append((list(rows), Path(path)))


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


class FakeTensor:
    """Minimal nested-list tensor double for adapter tests.

    It supports only the shape and arithmetic used by the verl reward adapter,
    so the tests never import torch.
    """

    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        if self.data and isinstance(self.data[0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data),)

    def size(self, dim):
        return self.shape[dim]

    def sum(self, dim=None):
        values = [item for row in self.data for item in (row if isinstance(row, list) else [row])]
        if dim is None:
            return sum(values)
        if dim == 1:
            return FakeTensor([sum(row) for row in self.data])
        raise ValueError(f"unsupported dim {dim}")

    def tolist(self):
        return self.data

    def __getitem__(self, key):
        if isinstance(key, tuple):
            row, column = key
            selected = self.data[row]
            if isinstance(column, slice):
                return FakeTensor(selected[column])
            return selected[column]
        if isinstance(key, slice):
            return FakeTensor(self.data[key])
        selected = self.data[key]
        if isinstance(selected, list):
            return FakeTensor(selected)
        return selected

    def __setitem__(self, key, value):
        if isinstance(value, FakeTensor):
            value = value.data
        if isinstance(key, tuple):
            row, column = key
            self.data[row][column] = value
            return
        self.data[key] = value

    def float(self):
        return self

    def new_zeros(self, shape):
        if len(shape) == 1:
            return FakeTensor([0.0] * shape[0])
        rows, columns = shape
        return FakeTensor([[0.0] * columns for _ in range(rows)])


class FakeDataProtoItem:
    """One row of a fake DataProto."""

    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch


class FakeDataProto:
    """DataProto-shaped double with batch tensors and non-tensor fields."""

    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch

    def __len__(self):
        return len(next(iter(self.batch.values())).data)

    def __getitem__(self, index):
        if isinstance(index, str):
            return self.non_tensor_batch[index]
        batch = {}
        for key, value in self.batch.items():
            row = value.data[index]
            batch[key] = FakeTensor(row) if isinstance(row, list) else row
        non_tensor_batch = {
            key: value[index] for key, value in self.non_tensor_batch.items()
        }
        return FakeDataProtoItem(batch, non_tensor_batch)


class TokenTableTokenizer:
    """Tokenizer double that maps token ids to text fragments."""

    def __init__(self, table):
        self.table = dict(table)

    def decode(self, ids, skip_special_tokens=True):
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(self.table.get(int(value), "") for value in values)
