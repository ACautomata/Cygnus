"""End-to-end QA reward tracer through the deferred replay-buffer seam."""

import tempfile
import unittest
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cygnus.adapters.data import DatasetSpec
from cygnus.adapters.deferred_scoring import (
    CygnusDeferredScoringReplayBuffer,
    DeferredScoringConfig,
    DeferredScoringFactory,
)
from cygnus.adapters.hotpot_qa_data import HotpotQaParquetExporter
from cygnus.reward.model import RewardDomain
from cygnus.reward.rubric import QaRubric
from cygnus.reward.rules import NormalizedExactMatchJudge
from tests.adapters.fakes import RecordingParquetWriter
from tests.reward.fakes import ForbiddenMathVerify

TRACED_DEFERRED = "cygnus/adapters/deferred_scoring.py"

QUESTION_ZERO = "What is 2 + 2? \n\nSupporting Information: two plus two is four."
QUESTION_ONE = (
    "Which tower is in Paris? \n\nSupporting Information: The Eiffel Tower is in Paris."
)
UPSTREAM_ROWS = [
    {
        "id": "qa-row-0",
        "problem": QUESTION_ZERO,
        "answer": "4",
        "source": "hotpot",
        "gold_removed": 1,
        "removed_titles": ["distractor zero"],
    },
    {
        "id": "qa-row-1",
        "problem": QUESTION_ONE,
        "answer": "Eiffel Tower",
        "source": "hotpot",
        "gold_removed": 1,
        "removed_titles": ["distractor one"],
    },
]


class UpstreamHotpotLibrary:
    """Serves fixed published HotPotQA-Modified split rows."""

    def __init__(self, rows):
        self.rows = list(rows)

    def load_dataset(self, dataset_id, name=None, split=None):
        return list(self.rows)


class RoundTripTokenizer:
    """Exact-chunk tokenizer double that round-trips text losslessly."""

    CHUNKS = re.compile(r"\S+\s*|\s+")

    def __init__(self):
        self.vocabulary = {}
        self.inverse = {}
        self.template_requests = []
        self.pad_token_id = 0

    def encode(self, text):
        token_ids = []
        for chunk in self.CHUNKS.findall(text):
            token = self.vocabulary.get(chunk)
            if token is None:
                token = len(self.vocabulary) + 1
                self.vocabulary[chunk] = token
                self.inverse[token] = chunk
            token_ids.append(token)
        return token_ids

    def decode(self, token_ids, skip_special_tokens=True):
        values = (
            token_ids.tolist()
            if hasattr(token_ids, "tolist")
            else list(token_ids)
        )
        return "".join(self.inverse.get(int(value), "") for value in values)

    def apply_chat_template(
        self, messages, add_generation_prompt, tokenize, **kwargs
    ):
        copied = [dict(message) for message in messages]
        self.template_requests.append(copied)
        return self.encode(self.serialize(copied))

    def serialize(self, messages):
        return "\n".join(
            f"[{message['role']}]\n{message['content']}"
            for message in messages
        )


class TensorRow:
    """One-dimensional tensor double with the operations used by the tracer."""

    def __init__(self, data, device="cpu", dtype=None):
        self.data = list(data)
        self.device = device
        self.dtype = dtype

    @property
    def shape(self):
        return (len(self.data),)

    def size(self, dim=None):
        if dim is None:
            return self.shape
        return self.shape[dim]

    def tolist(self):
        return list(self.data)

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return TensorRow(self.data[key], device=self.device)
        return self.data[key]

    def __setitem__(self, key, value):
        self.data[key] = value

    def sum(self):
        return sum(self.data)

    def unsqueeze(self, dim):
        if dim == 0:
            return TensorMatrix([list(self.data)])
        if dim == 1:
            return TensorColumn(list(self.data))
        raise ValueError(f"unsupported unsqueeze dim: {dim}")

    def to(self, dtype):
        return TensorRow(self.data, device=self.device, dtype=dtype)


class TensorColumn:
    """Column-vector double for length broadcasting."""

    def __init__(self, values):
        self.values = list(values)


class TensorMatrix:
    """Two-dimensional tensor double for masks and padded token rows."""

    def __init__(self, rows):
        self.rows = [list(row) for row in rows]

    @property
    def shape(self):
        width = len(self.rows[0]) if self.rows else 0
        return (len(self.rows), width)

    def size(self, dim=None):
        if dim is None:
            return self.shape
        return self.shape[dim]

    def __getitem__(self, key):
        if isinstance(key, slice):
            return TensorMatrix(self.rows[key])
        return TensorRow(self.rows[key])

    def __lt__(self, other):
        if isinstance(other, TensorColumn):
            positions = self.rows[0]
            return TensorMatrix(
                [
                    [int(position < length) for position in positions]
                    for length in other.values
                ]
            )
        raise TypeError(f"unsupported comparison: {type(other).__name__}")

    def to(self, dtype):
        return TensorMatrix(self.rows)


class TensorOffsets:
    """Offsets vector double for nested tensors."""

    def __init__(self, values):
        self.values = list(values)

    def diff(self):
        return TensorRow(
            [
                self.values[index + 1] - self.values[index]
                for index in range(len(self.values) - 1)
            ]
        )


class NestedTokenBatch:
    """Jagged prompt or response token field double."""

    def __init__(self, rows):
        self.rows = [list(row) for row in rows]

    def offsets(self):
        offsets = [0]
        for row in self.rows:
            offsets.append(offsets[-1] + len(row))
        return TensorOffsets(offsets)

    def to_padded_tensor(self, padding=0):
        width = max((len(row) for row in self.rows), default=0)
        return TensorMatrix(
            [row + [padding] * (width - len(row)) for row in self.rows]
        )


class NestedScoredTensor:
    """Jagged rm_scores field double recording per-token rewards."""

    def __init__(self, rows):
        self.rows = [
            row.tolist() if hasattr(row, "tolist") else list(row)
            for row in rows
        ]

    def tolist(self):
        return [list(row) for row in self.rows]


class FakeNestedNamespace:
    """torch.nested double."""

    def as_nested_tensor(self, rows, layout=None):
        return NestedScoredTensor(rows)


class FakeTorch:
    """Torch double covering the deferred row/sink tensor operations."""

    float32 = "float32"
    int64 = "int64"
    jagged = "jagged"

    def __init__(self):
        self.nested = FakeNestedNamespace()

    def zeros(self, length, dtype=None):
        return TensorRow([0.0] * length, dtype=dtype)

    def arange(self, width, device=None):
        return TensorRow(list(range(width)), device=device)

    def cat(self, tensors, dim=0):
        if dim != 1:
            raise ValueError(f"unsupported cat dim: {dim}")
        rows = [[] for _ in range(len(tensors[0].rows))]
        for tensor in tensors:
            for index, row in enumerate(tensor.rows):
                rows[index].extend(row)
        return TensorMatrix(rows)


class NumpyVector:
    """numpy.array result double with tolist."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


class NumpyArrayDouble:
    """Marker type for pytest's optional numpy scalar detection."""


class NumpyBooleanDouble:
    """Marker type for pytest's optional numpy boolean detection."""


class FakeNumpy:
    """Numpy double exposing array and pytest's scalar probes."""

    ndarray = NumpyArrayDouble
    bool_ = NumpyBooleanDouble

    def array(self, values):
        return NumpyVector(values)

    def isscalar(self, value):
        return isinstance(value, (bool, int, float, complex, str, bytes))


class TensorDictConverter:
    """verl tensordict conversion double."""

    def get_tensordict(self, fields):
        return dict(fields)


class InMemoryTransferQueue:
    """TransferQueue double that stores sampled rows and records writes."""

    def __init__(self, keys, columns):
        self.keys = list(keys)
        self.columns = {
            name: [list(value) if isinstance(value, list) else value
                   for value in values]
            for name, values in columns.items()
        }
        self.read_calls = []
        self.write_calls = []
        self.written_fields = {}

    def kv_batch_get(self, keys, partition_id, select_fields):
        self.read_calls.append(
            (list(keys), partition_id, list(select_fields))
        )
        data = {}
        for field in select_fields:
            if field in ("prompts", "responses"):
                data[field] = NestedTokenBatch(self.columns[field])
            else:
                data[field] = list(self.columns[field])
        return data

    def kv_batch_put(self, keys, partition_id, fields):
        self.write_calls.append(
            {
                "keys": list(keys),
                "partition_id": partition_id,
                "fields": fields,
            }
        )
        for name, value in fields.items():
            self.written_fields[name] = value


class SampledBatch:
    """Sampled training batch double with TransferQueue navigation metadata."""

    def __init__(self, keys, partition_id, tags):
        self.keys = list(keys)
        self.partition_id = partition_id
        self.tags = list(tags)


class SampleInnerBuffer:
    """Built-in sampler double returning a fixed sampled batch."""

    def __init__(self, batch, metrics):
        self.batch = batch
        self.metrics = metrics
        self.requests = []

    def sample(self, global_steps, partition_id, batch_size):
        self.requests.append((global_steps, partition_id, batch_size))
        return self.batch, self.metrics


class ScriptedReply:
    """One scripted scoring generation result or error."""

    def __init__(self, text=None, weight_step=5, error=None):
        self.text = text
        self.weight_step = weight_step
        self.error = error


class ScriptedPolicyClient:
    """Policy server client double that scripts scoring by solve marker."""

    def __init__(self, tokenizer, scripts):
        self.tokenizer = tokenizer
        self.scripts = {
            marker: list(replies) for marker, replies in scripts.items()
        }
        self.requests = []

    async def generate(self, request_id, prompt_ids, sampling_params):
        prompt_text = self.tokenizer.decode(
            prompt_ids, skip_special_tokens=True
        )
        marker = self.marker_in(prompt_text)
        self.requests.append(
            {
                "marker": marker,
                "prompt_text": prompt_text,
                "sampling_params": dict(sampling_params),
            }
        )
        if marker is None:
            raise AssertionError("unrecognized scoring prompt")
        replies = self.scripts[marker]
        if not replies:
            raise AssertionError(f"no scripted reply left for {marker}")
        reply = replies.pop(0)
        if reply.error is not None:
            raise reply.error
        return SimpleNamespace(
            token_ids=self.tokenizer.encode(reply.text),
            extra_fields={"global_steps": reply.weight_step},
            stop_reason="stop",
        )

    def marker_in(self, prompt_text):
        for marker in self.scripts:
            if marker in prompt_text:
                return marker
        return None


class ServerManagerDouble:
    """LLM server manager double returning the scripted policy client."""

    def __init__(self, client):
        self.client = client
        self.client_classes = []

    def get_client(self, client_cls):
        self.client_classes.append(client_cls)
        return self.client


class TracerTrainer:
    """Trainer double exposing the bound refill method and policy client."""

    def __init__(self, tokenizer, client):
        self.tokenizer = tokenizer
        self.llm_server_manager = ServerManagerDouble(client)
        self.config = None
        self.refill_calls = []

    def _add_prompts_to_generate(self, count):
        self.refill_calls.append(count)


class RolloutSpec:
    """One QA rollout placed in the sampled training batch."""

    def __init__(
        self,
        sample_index,
        session_id,
        marker,
        solve_segment,
        dataloader_step,
        min_generation_step,
        max_generation_step,
    ):
        self.sample_index = sample_index
        self.session_id = session_id
        self.marker = marker
        self.solve_segment = solve_segment
        self.dataloader_step = dataloader_step
        self.min_generation_step = min_generation_step
        self.max_generation_step = max_generation_step

    @property
    def group_id(self):
        return f"q{self.sample_index}"


class TracerRollouts:
    """The QA rollouts and scripted scoring segments for the tracer batch."""

    def specs(self):
        return [
            RolloutSpec(
                sample_index=0,
                session_id=0,
                marker="marker-a0",
                solve_segment=(
                    "<think>marker-a0: 2 + 2 = 4</think>"
                    "<answer>2 + 2</answer>"
                ),
                dataloader_step=2,
                min_generation_step=3,
                max_generation_step=3,
            ),
            RolloutSpec(
                sample_index=0,
                session_id=1,
                marker="marker-a1",
                solve_segment=(
                    "<think>marker-a1: four</think><answer>The 4.</answer>"
                ),
                dataloader_step=3,
                min_generation_step=2,
                max_generation_step=4,
            ),
            RolloutSpec(
                sample_index=0,
                session_id=2,
                marker="marker-a2",
                solve_segment=(
                    "<think>marker-a2: 2 + 2 = 4</think><answer>5</answer>"
                ),
                dataloader_step=4,
                min_generation_step=4,
                max_generation_step=4,
            ),
            RolloutSpec(
                sample_index=0,
                session_id=3,
                marker="marker-a3",
                solve_segment="<think>marker-a3: still thinking</think>",
                dataloader_step=2,
                min_generation_step=2,
                max_generation_step=3,
            ),
            RolloutSpec(
                sample_index=1,
                session_id=0,
                marker="marker-b0",
                solve_segment=(
                    "<think>marker-b0: Eiffel Tower</think>"
                    "<answer>the eiffel tower.</answer>"
                ),
                dataloader_step=5,
                min_generation_step=5,
                max_generation_step=5,
            ),
            RolloutSpec(
                sample_index=1,
                session_id=1,
                marker="marker-b1",
                solve_segment=(
                    "<think>marker-b1: Louvre</think><answer>Louvre</answer>"
                ),
                dataloader_step=1,
                min_generation_step=1,
                max_generation_step=2,
            ),
        ]

    def scripts(self):
        return {
            "marker-a0": [
                ScriptedReply(
                    "<analysis>checking</analysis><confidence>0.8</confidence>"
                )
            ],
            "marker-a1": [
                ScriptedReply("<analysis>no confidence</analysis>"),
                ScriptedReply("80"),
            ],
            "marker-a2": [
                ScriptedReply("<analysis>still no confidence</analysis>"),
                ScriptedReply("not a number"),
            ],
            "marker-a3": [
                ScriptedReply(
                    "<analysis>checking</analysis><confidence>0.8</confidence>"
                )
            ],
            "marker-b0": [
                ScriptedReply("<analysis>no confidence</analysis>"),
                ScriptedReply("still no confidence"),
            ],
            "marker-b1": [
                ScriptedReply(error=RuntimeError("server paused"))
            ],
        }


EXPECTED_REWARDS = [0.68, 1.48, 0.68, 0.0, 1.375, 0.875]
EXPECTED_FORMATS = [1, 1, 1, 0, 1, 1]
EXPECTED_OUTCOMES = [0, 1, 0, 0, 1, 0]
EXPECTED_CONFIDENCES = [0.8, 0.8, 0.8, 0.8, 0.5, 0.5]
EXPECTED_BRIER = [0.36, 0.96, 0.36, 0.0, 0.75, 0.75]
EXPECTED_PARSE_STATUS = [
    "success",
    "reasked_success",
    "imputed",
    "success",
    "imputed",
    "imputed",
]
EXPECTED_SCORING_STATUS = [
    "success",
    "reasked_success",
    "failed",
    "success",
    "failed",
    "error",
]
EXPECTED_ROLLOUT_IDS = [
    "q0:0",
    "q0:1",
    "q0:2",
    "q0:3",
    "q1:0",
    "q1:1",
]
TRAINER_STEP = 6
TRANSPORT_FIELDS = {
    "rm_scores",
    "reward",
    "format",
    "outcome",
    "acc",
    "brier_term",
    "overlong_penalty",
    "confidence",
    "parse_status",
}


class QaTracerRun:
    """The observable result of one deferred replay-buffer tracer pass."""

    def __init__(self, **values):
        self.__dict__.update(values)


class QaDeferredTracer:
    """Builds and runs the exported-sample QA deferred tracer locally."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.tokenizer = RoundTripTokenizer()
        self.writer = RecordingParquetWriter()
        self.exporter = HotpotQaParquetExporter(
            dataset_library=UpstreamHotpotLibrary(UPSTREAM_ROWS),
            writer=self.writer,
        )
        self.forbidden_math = ForbiddenMathVerify()

    def run(self):
        rows = self.export_qa_rows()
        specs = TracerRollouts().specs()
        client = ScriptedPolicyClient(
            self.tokenizer, TracerRollouts().scripts()
        )
        trainer = TracerTrainer(self.tokenizer, client)
        queue = self.build_queue(rows, specs)
        batch = SampledBatch(
            keys=[f"trajectory-{index}" for index in range(len(specs))],
            partition_id="train",
            tags=[
                {
                    "min_global_steps": spec.min_generation_step,
                    "max_global_steps": spec.max_generation_step,
                }
                for spec in specs
            ],
        )
        inner = SampleInnerBuffer(batch, {"sampled": len(specs)})
        config = DeferredScoringConfig(
            enabled=True,
            evidence_dir=str(self.tmp_path / "deferred_scoring"),
            diagnostics_dir=str(self.tmp_path / "reward_diagnostics"),
        )
        self.install_doubles(queue)
        sampler = CygnusDeferredScoringReplayBuffer(
            trainer_mode="colocate_async",
            trainer_config={},
            max_off_policy_threshold=8,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            refill_fn=trainer._add_prompts_to_generate,
            inner=inner,
            pass_factory=DeferredScoringFactory(),
            config=config,
        )
        result_batch, metrics = sampler.sample(
            global_steps=TRAINER_STEP,
            partition_id="train",
            batch_size=len(specs),
        )
        return QaTracerRun(
            rows=rows,
            specs=specs,
            tokenizer=self.tokenizer,
            client=client,
            trainer=trainer,
            queue=queue,
            inner=inner,
            sampler=sampler,
            batch=result_batch,
            metrics=metrics,
            response_lengths=[
                len(self.tokenizer.encode(spec.solve_segment))
                for spec in specs
            ],
            forbidden_math=self.forbidden_math,
            evidence=self.read_jsonl(self.tmp_path / "deferred_scoring"),
            diagnostics=self.read_jsonl(
                self.tmp_path / "reward_diagnostics"
            ),
        )

    def export_qa_rows(self):
        path = self.exporter.export(
            DatasetSpec(
                name="hotpot-qa-modified",
                dataset_id="mehuldamani/hotpot_qa",
                split="train",
                question_field="problem",
                answer_field="answer",
                correctness="exact",
            ),
            self.tmp_path,
        )
        assert path == self.tmp_path / "train.parquet"
        rows, _ = self.writer.calls[0]
        return rows

    def build_queue(self, rows, specs):
        prompts = []
        responses = []
        raw_prompts = []
        reward_models = []
        uids = []
        session_ids = []
        global_steps = []
        placeholder_scores = []
        for spec in specs:
            row = rows[spec.sample_index]
            prompt_tokens = self.tokenizer.encode(
                self.tokenizer.serialize(row["prompt"])
            )
            response_tokens = self.tokenizer.encode(spec.solve_segment)
            prompts.append(prompt_tokens)
            responses.append(response_tokens)
            raw_prompts.append([dict(message) for message in row["prompt"]])
            reward_models.append(dict(row["reward_model"]))
            uids.append(spec.group_id)
            session_ids.append(spec.session_id)
            global_steps.append(spec.dataloader_step)
            placeholder_scores.append([0.25] * len(response_tokens))
        keys = [f"trajectory-{index}" for index in range(len(specs))]
        return InMemoryTransferQueue(
            keys,
            {
                "prompts": prompts,
                "responses": responses,
                "raw_prompt": raw_prompts,
                "reward_model": reward_models,
                "uid": uids,
                "session_id": session_ids,
                "global_steps": global_steps,
                "rm_scores": placeholder_scores,
            },
        )

    def install_doubles(self, queue):
        self.monkeypatch.setenv("CYGNUS_REWARD_DOMAIN", "qa")
        self.monkeypatch.delenv("CYGNUS_REWARD_SHAPE", raising=False)
        self.monkeypatch.delenv("CYGNUS_REWARD_TAU", raising=False)
        self.monkeypatch.setattr(
            DeferredScoringFactory, "_client_class", lambda self: object
        )
        self.monkeypatch.setattr(
            "cygnus.reward.rules.verify", self.forbidden_math
        )
        self.monkeypatch.setitem(sys.modules, "torch", FakeTorch())
        self.monkeypatch.setitem(sys.modules, "numpy", FakeNumpy())
        self.monkeypatch.setitem(
            sys.modules,
            "transfer_queue",
            SimpleNamespace(
                kv_batch_get=queue.kv_batch_get,
                kv_batch_put=queue.kv_batch_put,
            ),
        )
        self.monkeypatch.setitem(
            sys.modules,
            "verl.utils.tensordict_utils",
            SimpleNamespace(
                get_tensordict=TensorDictConverter().get_tensordict
            ),
        )

    def read_jsonl(self, directory):
        files = sorted(Path(directory).glob("*.jsonl"))
        assert len(files) == 1
        return [
            json.loads(line)
            for line in files[0].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class TracerAssertions:
    """Runs the tracer and exposes field-conversion helpers."""

    def run(self, tmp_path, monkeypatch):
        return QaDeferredTracer(tmp_path, monkeypatch).run()

    def values(self, fields, name):
        vector = fields[name]
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    def contains(self, prompt_text, message):
        return f"[{message['role']}]\n{message['content']}" in prompt_text


class TestQaDeferredTracer(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def test_qa_deferred_replay_buffer_writes_back_qa_rewards_and_audit_fields(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        run = TracerAssertions().run(tmp_path, monkeypatch)

        assert run.inner.requests == [(TRAINER_STEP, "train", 6)]
        assert run.batch is run.inner.batch
        assert run.metrics == {"sampled": 6}
        assert [row["rollout_id"] for row in run.diagnostics] == EXPECTED_ROLLOUT_IDS

        assert len(run.queue.read_calls) == 1
        keys, partition, fields_requested = run.queue.read_calls[0]
        assert keys == run.batch.keys
        assert partition == "train"
        assert fields_requested == [
            "prompts",
            "responses",
            "raw_prompt",
            "reward_model",
            "uid",
            "session_id",
            "global_steps",
        ]

        assert len(run.queue.write_calls) == 1
        write = run.queue.write_calls[0]
        assert write["keys"] == run.batch.keys
        assert write["partition_id"] == "train"
        fields = write["fields"]
        assert set(fields) == TRANSPORT_FIELDS
        assert "responses" not in fields
        assert "attention_mask" not in fields
        assert "response_mask" not in fields
        assert "prompts" not in fields
        assert run.queue.written_fields["rm_scores"] is fields["rm_scores"]

        rm_scores = fields["rm_scores"].tolist()
        assert len(rm_scores) == 6
        for index, expected_reward in enumerate(EXPECTED_REWARDS):
            row = rm_scores[index]
            assert len(row) == run.response_lengths[index]
            assert row[-1] == pytest.approx(expected_reward)
            assert all(value == 0.0 for value in row[:-1])
            assert row != run.queue.columns["rm_scores"][index]
        assert all(
            0.25 not in row for row in rm_scores
        ), "placeholder rewards must not survive the deferred write"
        assert [float(v) for v in TracerAssertions().values(fields, "reward")] == pytest.approx(
            EXPECTED_REWARDS
        )
        assert [int(v) for v in TracerAssertions().values(fields, "format")] == EXPECTED_FORMATS
        assert [int(v) for v in TracerAssertions().values(fields, "outcome")] == EXPECTED_OUTCOMES
        assert [int(v) for v in TracerAssertions().values(fields, "acc")] == EXPECTED_OUTCOMES
        assert [float(v) for v in TracerAssertions().values(fields, "confidence")] == pytest.approx(
            EXPECTED_CONFIDENCES
        )
        assert [float(v) for v in TracerAssertions().values(fields, "brier_term")] == pytest.approx(
            EXPECTED_BRIER
        )
        assert [
            float(v) for v in TracerAssertions().values(fields, "overlong_penalty")
        ] == pytest.approx([0.0] * 6)
        assert list(TracerAssertions().values(fields, "parse_status")) == EXPECTED_PARSE_STATUS

        assert run.queue.columns["responses"] == [
            run.tokenizer.encode(spec.solve_segment) for spec in run.specs
        ]
        assert run.queue.columns["rm_scores"][0] == [0.25] * run.response_lengths[0]

    def test_qa_deferred_tracer_uses_the_qa_rubric_and_the_verbatim_solve_segment(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        run = TracerAssertions().run(tmp_path, monkeypatch)

        for row in run.rows:
            assert row["extra_info"]["task"] == "qa"
            assert row["extra_info"]["correctness"] == "exact"
            assert row["extra_info"]["judge"] == "normalized_exact_match"

        requests_by_marker = {}
        for request in run.client.requests:
            requests_by_marker.setdefault(request["marker"], []).append(request)

        assert {marker: len(requests) for marker, requests in requests_by_marker.items()} == {
            "marker-a0": 1,
            "marker-a1": 2,
            "marker-a2": 2,
            "marker-a3": 1,
            "marker-b0": 2,
            "marker-b1": 1,
        }
        for spec in run.specs:
            row = run.rows[spec.sample_index]
            prompt_messages = [dict(message) for message in row["prompt"]]
            for request in requests_by_marker[spec.marker]:
                prompt_text = request["prompt_text"]
                assert TracerAssertions().contains(prompt_text, prompt_messages[0])
                assert TracerAssertions().contains(prompt_text, prompt_messages[1])
                assert f"[assistant]\n{spec.solve_segment}" in prompt_text
                assert "evidence" in prompt_text.lower()
                assert "entail" in prompt_text.lower()
                assert "paragraph" in prompt_text.lower()
                assert "entity" in prompt_text.lower()
                assert "contradict" in prompt_text.lower()
                assert "arithmetic" not in prompt_text.lower()
                assert "signs" not in prompt_text.lower()
                assert "units" not in prompt_text.lower()
                assert "Do not modify or rewrite the solution" in prompt_text
                assert "four checks above in order" in prompt_text
            first = requests_by_marker[spec.marker][0]
            assert first["sampling_params"]["temperature"] == 0.0
            assert first["sampling_params"]["top_p"] == 1.0
            assert first["sampling_params"]["top_k"] == -1
            assert first["sampling_params"]["max_tokens"] == 512
            assert first["sampling_params"]["logprobs"] is False
            for reask in requests_by_marker[spec.marker][1:]:
                assert reask["sampling_params"]["temperature"] == 0.0
                assert reask["sampling_params"]["max_tokens"] == 20
                assert reask["sampling_params"]["logprobs"] is False

        pass_ = run.sampler.scoring_pass
        assert pass_ is not None
        assert pass_.entry_factory.domain() is RewardDomain.QA
        assert isinstance(pass_.scoring_policy.rubric, QaRubric)
        assert isinstance(
            pass_.scoring_policy.outcome_judge, NormalizedExactMatchJudge
        )
        assert pass_.scoring_policy.rubric is pass_.runner.scoring.rubric
        assert run.trainer.llm_server_manager.client_classes == [object]
        assert run.forbidden_math.calls == 0

    def test_qa_deferred_evidence_records_steps_versions_and_recomputable_qa_diagnostics(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        run = TracerAssertions().run(tmp_path, monkeypatch)

        evidence = run.evidence
        assert len(evidence) == 6
        assert [row["rollout_id"] for row in evidence] == EXPECTED_ROLLOUT_IDS
        assert [row["group_id"] for row in evidence] == [
            "q0",
            "q0",
            "q0",
            "q0",
            "q1",
            "q1",
        ]
        assert [row["session_id"] for row in evidence] == [0, 1, 2, 3, 0, 1]
        assert [row["trainer_step"] for row in evidence] == [TRAINER_STEP] * 6
        assert [row["dataloader_step"] for row in evidence] == [2, 3, 4, 2, 5, 1]
        assert [row["solve_weight_step"] for row in evidence] == [3, 2, 4, 2, 5, 1]
        assert [row["solve_weight_step_max"] for row in evidence] == [
            3,
            4,
            4,
            3,
            5,
            2,
        ]
        assert [row["scoring_weight_step"] for row in evidence] == [
            5,
            5,
            5,
            5,
            5,
            None,
        ]
        assert [row["reask_weight_step"] for row in evidence] == [
            None,
            5,
            5,
            None,
            5,
            None,
        ]
        assert [row["solve_staleness_versions"] for row in evidence] == [
            2,
            3,
            1,
            3,
            0,
            4,
        ]
        assert [row["solve_staleness_freshest_versions"] for row in evidence] == [
            2,
            1,
            1,
            2,
            0,
            3,
        ]
        assert [row["version_gap_generation_to_scoring"] for row in evidence] == [
            2,
            1,
            1,
            2,
            0,
            None,
        ]
        assert [row["kernel_parse_status"] for row in evidence] == EXPECTED_PARSE_STATUS
        assert [row["scoring_parse_status"] for row in evidence] == EXPECTED_SCORING_STATUS
        assert [row["scoring_error"] for row in evidence] == [
            None,
            None,
            None,
            None,
            None,
            "RuntimeError: server paused",
        ]
        assert [row["format"] for row in evidence] == EXPECTED_FORMATS
        assert [row["outcome"] for row in evidence] == EXPECTED_OUTCOMES
        assert [row["brier_term"] for row in evidence] == pytest.approx(EXPECTED_BRIER)
        assert [row["reward"] for row in evidence] == pytest.approx(EXPECTED_REWARDS)
        assert [row["confidence"] for row in evidence] == pytest.approx(
            EXPECTED_CONFIDENCES
        )
        assert [row["reward_shape"] for row in evidence] == ["paper"] * 6
        assert [row["gate"] for row in evidence] == [None] * 6
        assert [row["shape_term"] for row in evidence] == [None] * 6
        assert [row["reward_tau"] for row in evidence] == [None] * 6

        for row in evidence:
            if row["scoring_weight_step"] is not None:
                assert row["scoring_weight_step"] == TRAINER_STEP - 1
                assert (
                    row["version_gap_generation_to_scoring"]
                    == row["scoring_weight_step"] - row["solve_weight_step_max"]
                )
            if row["format"] == 0:
                assert row["reward"] == 0.0
                assert row["brier_term"] == 0.0
            else:
                assert row["brier_term"] == pytest.approx(
                    1.0 - (row["outcome"] - row["confidence"]) ** 2
                )
                assert row["reward"] == pytest.approx(
                    0.5 + 0.5 * row["outcome"] + 0.5 * row["brier_term"]
                )

        diagnostics = run.diagnostics
        assert len(diagnostics) == 6
        assert [row["rollout_id"] for row in diagnostics] == EXPECTED_ROLLOUT_IDS
        assert [row["group_id"] for row in diagnostics] == [
            "q0",
            "q0",
            "q0",
            "q0",
            "q1",
            "q1",
        ]
        assert [row["session_id"] for row in diagnostics] == [0, 1, 2, 3, 0, 1]
        assert [row["global_steps"] for row in diagnostics] == [TRAINER_STEP] * 6
        assert [row["gold_answer"] for row in diagnostics] == [
            "4",
            "4",
            "4",
            "4",
            "Eiffel Tower",
            "Eiffel Tower",
        ]
        assert [row["format"] for row in diagnostics] == EXPECTED_FORMATS
        assert [row["outcome"] for row in diagnostics] == EXPECTED_OUTCOMES
        assert [row["confidence"] for row in diagnostics] == pytest.approx(
            EXPECTED_CONFIDENCES
        )
        assert [row["parse_status"] for row in diagnostics] == EXPECTED_PARSE_STATUS
        assert [row["scoring_parse_status"] for row in diagnostics] == EXPECTED_SCORING_STATUS
        assert [row["brier_term"] for row in diagnostics] == pytest.approx(EXPECTED_BRIER)
        assert [row["reward"] for row in diagnostics] == pytest.approx(EXPECTED_REWARDS)
