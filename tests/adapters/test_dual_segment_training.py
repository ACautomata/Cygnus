"""verl adapter for the rubric-rlcr-st solve and scoring training rows."""

import unittest
import tempfile
from pathlib import Path
import asyncio
import importlib as python_importlib
import sys
from dataclasses import dataclass, field, replace

import pytest

from cygnus.adapters import dual_segment_training, health
from cygnus.adapters.dual_segment_training import (
    DualSegmentAgentLoopManager,
    DualSegmentAgentLoopWorker,
    DualSegmentBatchExpander,
    DualSegmentRewardRouter,
    DualSegmentRollout,
    DualSegmentRolloutReader,
    DualSegmentRowConverter,
    DualSegmentTransferQueueWriter,
    ExpandedBatchWriter,
    ScoredSegmentOutput,
    VerlTokenizerFactory,
)
from cygnus.adapters.segment_loss_update import (
    SegmentLossUpdateSeam,
    SegmentUpdateTelemetryLog,
)
from cygnus.adapters.verl_reward import VerlRolloutReader
from cygnus.adapters.scoring_segment import TextGeneration
from cygnus.adapters.scoring_training_loop import ScoringTrainingAgentLoop
from cygnus.adapters.verl_reward import VerlRewardManager
from cygnus.reward.scoring_arm import (
    ScoringTrainingConfig,
    SegmentTrajectory,
    SegmentType,
)
from cygnus.reward.segment_training import (
    GrpoAdvantageEstimator,
    SegmentTrainingRowBuilder,
)
from tests.adapters.fakes import (
    FakeDataProto,
    FakeDataProtoItem,
    FakeTensor,
    TokenTableTokenizer,
)

SYSTEM_PROMPT = "You are a careful assistant."
SOLVE_VALID = "3 + 4 = 7</think><answer>7</answer>"
SOLVE_WRONG = "3 + 4 = 8</think><answer>8</answer>"
GOLD_ANSWER = "GOLD-ANSWER-7"
QUESTION = "What is 3 + 4?"
RAW_PROMPT = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": f"\n\nPROBLEM: {QUESTION}\n\n"},
]
TOKEN_TABLE = {
    1: "prompt-1",
    2: "3 + 4 = 7",
    3: "</think>",
    4: "<answer>7</answer>",
    5: "3 + 4 = 8",
    6: "<answer>8</answer>",
    20: "<analysis>",
    21: "</confidence>",
}


PRODUCTION_PATH = "cygnus/adapters/dual_segment_training.py"


class Queue:
    def __init__(self):
        self.calls = []

    async def async_kv_batch_put(self, **kwargs):
        self.calls.append(kwargs)
        return "stored"


class SegmentTensorDictAdapter:
    def list_of_dict_to_tensordict(self, fields):
        return fields


class Torch:
    int64 = "int64"
    float32 = "float32"

    def tensor(self, values, dtype=None):
        return FakeTensor(list(values))

    def cat(self, values, dim=0):
        return FakeTensor(
            [item for value in values for item in value.data]
        )

    def arange(self, length, dtype=None):
        return FakeTensor(list(range(length)))

    def ones_like(self, value):
        return FakeTensor([1] * len(value.data))

    def zeros_like(self, value, dtype=None):
        return FakeTensor([0] * len(value.data))


class FakeOutcomeJudge:
    def is_correct(self, gold_answer, answer):
        return str(gold_answer) == GOLD_ANSWER and str(answer) == "7"


@dataclass
class Metrics:
    generate_sequences: float = 1.25


@dataclass
class FakeSolveOutput:
    prompt_ids: list
    response_ids: list
    response_mask: list
    response_logprobs: list | None = None
    extra_fields: dict = field(default_factory=dict)
    metrics: Metrics = field(default_factory=Metrics)


class FakeTokenizer:
    def __init__(self, table):
        self.table = dict(table)
        self.template_requests = []

    def decode(self, token_ids, skip_special_tokens=True):
        values = token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids
        return "".join(self.table.get(int(token), "") for token in values)

    def apply_chat_template(
        self, messages, add_generation_prompt, tokenize, **kwargs
    ):
        self.template_requests.append([dict(message) for message in messages])
        return [len(messages), len(messages[-1]["content"])]


class FakeSolveLoop:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    async def run(self, sampling_params, **kwargs):
        return self.outputs.pop(0)


class FakeScoringGenerator:
    def __init__(self, generations):
        self.generations = list(generations)
        self.requests = []

    async def generate(self, prompt_ids, sampling_params):
        self.requests.append((list(prompt_ids), dict(sampling_params)))
        return self.generations.pop(0)


class FailingScoringGenerator:
    """Scoring generator double that fails the scoring generation."""

    async def generate(self, prompt_ids, sampling_params):
        raise RuntimeError("server unavailable")


class RolloutHarness:
    """Runs the #146 dual-segment loop with deterministic fakes."""

    def make(self, solve_outputs, generations):
        tokenizer = FakeTokenizer(TOKEN_TABLE)
        loop = ScoringTrainingAgentLoop(
            solve_loop=FakeSolveLoop(solve_outputs),
            scoring_generator=FakeScoringGenerator(generations),
            tokenizer=tokenizer,
            config=ScoringTrainingConfig(),
        )
        return loop, tokenizer

    def extra_fields(self, solve_outputs, generations):
        loop, tokenizer = self.make(solve_outputs, generations)
        outputs = [
            asyncio.run(loop.run({}, **DualSegmentRolloutFixture().make_kwargs(session_id)))
            for session_id in range(len(solve_outputs))
        ]
        return [output.extra_fields for output in outputs], tokenizer


class FakeRolloutManager:
    """Inner AgentLoopManager double that fills solve rollouts in place."""

    def __init__(self, extra_fields_list, solve_tokens_list):
        self.extra_fields_list = list(extra_fields_list)
        self.solve_tokens_list = [list(tokens) for tokens in solve_tokens_list]
        self.batches = []

    def generate_sequences(self, prompts):
        self.batches.append(prompts)
        prompts.batch["responses"] = FakeTensor(
            [list(tokens) for tokens in self.solve_tokens_list]
        )
        prompts.batch["attention_mask"] = FakeTensor(
            [[1] * (2 + len(tokens)) for tokens in self.solve_tokens_list]
        )
        prompts.non_tensor_batch["tool_extra_fields"] = list(
            self.extra_fields_list
        )


class SingleRowArray:
    """A one-row numpy-array-like non-tensor value."""

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeDType:
    """Minimal numpy dtype double with the kind and width attributes."""

    def __init__(self, kind, width=None):
        self.kind = kind
        self.width = width


class FakeArray:
    """Minimal numpy ndarray double that truncates fixed-width strings."""

    def __init__(self, values, dtype=None):
        self.dtype = dtype
        self.values = list(values)
        if getattr(dtype, "kind", None) in ("U", "S"):
            width = getattr(dtype, "width", None)
            if width is not None:
                self.values = [str(value)[:width] for value in values]

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


FakeArray.__module__ = "numpy"


class FakeNumpy:
    """A numpy module double whose array() honours the requested dtype."""

    def array(self, values, dtype=None):
        return FakeArray(values, dtype)


class TruncatingNumpy:
    """A numpy module double that truncates every string to the old width."""

    def array(self, values, dtype=None):
        return FakeArray(
            [
                str(value)[:7] if isinstance(value, str) else value
                for value in values
            ],
            dtype,
        )


class MissingNumpyImportlib:
    """An importlib double that reports numpy as unavailable."""

    def import_module(self, name):
        if name == "numpy":
            raise ModuleNotFoundError("No module named 'numpy'")
        return python_importlib.import_module(name)


class ExtraTensorRolloutManager:
    """Inner manager double that also fills extra tensor keys."""

    def __init__(self, fields, tokens):
        self.inner = FakeRolloutManager(fields, tokens)

    def generate_sequences(self, prompts):
        self.inner.generate_sequences(prompts)
        prompts.batch["loss_mask"] = FakeTensor(
            [[1] * len(tokens) for tokens in self.inner.solve_tokens_list]
        )
        prompts.batch["rollout_log_probs"] = FakeTensor(
            [[-0.5] * len(tokens) for tokens in self.inner.solve_tokens_list]
        )


class DualSegmentRolloutFixture:
    """Deterministic construction for this module's external-contract tests."""

    def scoring_text(self, confidence: float) -> str:
        return (
            "<analysis>\n"
            "1. Uncertain reasoning: no uncertain step.\n"
            "2. Calculation fidelity: the arithmetic is checked.\n"
            "3. Independent verification: a second method agrees.\n"
            "4. Answer alignment: the answer matches the question.\n"
            "</analysis>\n"
            f"<confidence>{confidence}</confidence>"
        )

    def solve_output(self, response_ids):
        return FakeSolveOutput(
            prompt_ids=[1, 2],
            response_ids=list(response_ids),
            response_mask=[1, 1, 1],
            response_logprobs=[-0.1, -0.2, -0.3],
            extra_fields={"global_steps": 7},
        )

    def generation(self, confidence, **overrides):
        values = {
            "text": DualSegmentRolloutFixture().scoring_text(confidence),
            "token_ids": (20, 21),
            "stop_reason": "completed",
            "weight_step": 7,
            "logprobs": (-0.4, -0.5),
        }
        values.update(overrides)
        return TextGeneration(**values)

    def make_kwargs(self, session_id):
        return {
            "raw_prompt": [dict(message) for message in RAW_PROMPT],
            "uid": "group-1",
            "session_id": session_id,
            "global_steps": 7,
            "extra_info": {"question": QUESTION},
            "reward_model": {"ground_truth": GOLD_ANSWER},
        }

    def builder(self):
        return SegmentTrainingRowBuilder(outcome_judge=FakeOutcomeJudge())

    def converter(self, tokenizer):
        return DualSegmentRowConverter(tokenizer, builder=DualSegmentRolloutFixture().builder())

    def rollouts(self, extra_fields_list):
        return [
            DualSegmentRollout(
                question=QUESTION,
                gold_answer=GOLD_ANSWER,
                extra_fields=extra_fields,
            )
            for extra_fields in extra_fields_list
        ]

    def make_data_proto(self, extra_fields_list, solve_tokens_list):
        return FakeDataProto(
            batch={
                "prompts": FakeTensor([[1, 2] for _ in extra_fields_list]),
                "responses": FakeTensor(
                    [list(tokens) for tokens in solve_tokens_list]
                ),
                "attention_mask": FakeTensor(
                    [[1] * (2 + len(tokens)) for tokens in solve_tokens_list]
                ),
            },
            non_tensor_batch={
                "uid": ["group-1" for _ in extra_fields_list],
                "session_id": list(range(len(extra_fields_list))),
                "global_steps": [7 for _ in extra_fields_list],
                "reward_model": [
                    {"style": "rule", "ground_truth": GOLD_ANSWER}
                    for _ in extra_fields_list
                ],
                "extra_info": [
                    {"question": QUESTION} for _ in extra_fields_list
                ],
                "raw_prompt": [
                    [dict(message) for message in RAW_PROMPT]
                    for _ in extra_fields_list
                ],
                "tool_extra_fields": list(extra_fields_list),
            },
        )

    def single_row(self, expanded, index):
        return FakeDataProto(
            batch={
                key: FakeTensor([value.data[index]])
                for key, value in expanded.batch.items()
            },
            non_tensor_batch={
                key: [value[index]]
                for key, value in expanded.non_tensor_batch.items()
            },
        )

    def segment_manager(self, tokenizer):
        return VerlRewardManager(
            config=None,
            tokenizer=tokenizer,
            scoring_arm="rubric-rlcr-st",
            scoring_config=ScoringTrainingConfig(),
            segment_router=DualSegmentRewardRouter(
                tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
            ),
        )

    def rollout_data(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = FakeDataProto(
            batch={"prompts": FakeTensor([[1, 2], [1, 2]])},
            non_tensor_batch={
                "uid": ["group-1", "group-1"],
                "session_id": [0, 1],
                "global_steps": [1, 1],
                "reward_model": [
                    {"style": "rule", "ground_truth": GOLD_ANSWER},
                    {"style": "rule", "ground_truth": GOLD_ANSWER},
                ],
                "extra_info": [
                    {"question": QUESTION},
                    {"question": QUESTION},
                ],
                "raw_prompt": [
                    [dict(message) for message in RAW_PROMPT],
                    [dict(message) for message in RAW_PROMPT],
                ],
            },
        )
        return data, extra_fields_list, tokenizer


class TestDualSegmentTraining(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def _monkeypatch(self):
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        return monkeypatch

    def test_dual_segment_generation_becomes_two_independent_training_rows(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )

        batch = DualSegmentRolloutFixture().converter(tokenizer).convert(DualSegmentRolloutFixture().rollouts(extra_fields_list))
        result = GrpoAdvantageEstimator().compute(
            batch.solve_rows + batch.scoring_rows
        )

        assert len(batch.solve_rows) == 2
        assert len(batch.scoring_rows) == 2
        assert batch.missing_pairs == ()
        solve_rows = result.rows[:2]
        scoring_rows = result.rows[2:]
        assert [row.segment_type for row in solve_rows] == [
            SegmentType.SOLVE,
            SegmentType.SOLVE,
        ]
        assert [row.segment_type for row in scoring_rows] == [
            SegmentType.SCORING,
            SegmentType.SCORING,
        ]
        assert [row.training_uid for row in solve_rows] == [
            "group-1:solve",
            "group-1:solve",
        ]
        assert [row.training_uid for row in scoring_rows] == [
            "group-1:scoring",
            "group-1:scoring",
        ]
        assert [row.source_rollout_id for row in solve_rows] == [
            "group-1:0",
            "group-1:1",
        ]
        assert [row.source_rollout_id for row in scoring_rows] == [
            "group-1:0",
            "group-1:1",
        ]
        assert [row.prompt_ids for row in solve_rows] == [(1, 2), (1, 2)]
        expected_scoring_prompts = [
            SegmentTrajectory.from_dict(
                extra_fields["scoring_trajectory"]
            ).prompt_ids
            for extra_fields in extra_fields_list
        ]
        assert [row.prompt_ids for row in scoring_rows] == expected_scoring_prompts
        assert [row.loss_mask for row in solve_rows] == [(1, 1, 1), (1, 1, 1)]
        assert [row.loss_mask for row in scoring_rows] == [(1, 1), (1, 1)]
        assert [row.old_logprobs for row in solve_rows] == [
            (-0.1, -0.2, -0.3),
            (-0.1, -0.2, -0.3),
        ]
        assert [row.old_logprobs for row in scoring_rows] == [
            (-0.4, -0.5),
            (-0.4, -0.5),
        ]
        assert [row.reward for row in solve_rows] == pytest.approx([1.48, 0.875])
        assert [row.reward for row in scoring_rows] == pytest.approx([0.96, 0.75])
        solve_advantages = [row.advantage for row in solve_rows]
        scoring_advantages = [row.advantage for row in scoring_rows]
        assert solve_advantages == pytest.approx([0.3025, -0.3025])
        assert scoring_advantages == pytest.approx([0.105, -0.105])
        assert solve_advantages != pytest.approx(scoring_advantages)
        assert GOLD_ANSWER not in tokenizer.template_requests[0][1]["content"]

    def test_mixed_uid_advantage_computation_is_rejected(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        batch = DualSegmentRolloutFixture().converter(tokenizer).convert(DualSegmentRolloutFixture().rollouts(extra_fields_list))
        mixed_solve = replace(batch.solve_rows[0], group_uid="group-1")
        mixed_scoring = replace(batch.scoring_rows[0], group_uid="group-1")

        with pytest.raises(ValueError, match="mixes segment types"):
            GrpoAdvantageEstimator().compute([mixed_solve, mixed_scoring])

    def test_batch_expansion_splits_each_rollout_into_two_rows(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])

        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

        assert len(expanded.batch["prompts"].data) == 4
        assert expanded.non_tensor_batch["uid"] == [
            "group-1:solve",
            "group-1:scoring",
            "group-1:solve",
            "group-1:scoring",
        ]
        assert expanded.non_tensor_batch["segment_type"] == [
            "solve",
            "scoring",
            "solve",
            "scoring",
        ]
        assert expanded.non_tensor_batch["source_rollout_id"] == [
            "group-1:0",
            "group-1:0",
            "group-1:1",
            "group-1:1",
        ]
        assert expanded.batch["responses"].data == [
            [2, 3, 4],
            [20, 21, 0],
            [5, 3, 6],
            [20, 21, 0],
        ]
        assert expanded.batch["attention_mask"].data == [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0],
        ]
        fields = expanded.non_tensor_batch["segment_fields"]
        assert [item["segment_type"] for item in fields] == [
            "solve",
            "scoring",
            "solve",
            "scoring",
        ]
        assert [item["reward"] for item in fields] == pytest.approx(
            [1.48, 0.96, 0.875, 0.75]
        )
        assert [item["advantage"] for item in fields] == pytest.approx(
            [0.3025, 0.105, -0.3025, -0.105]
        )
        assert [item["effective_tokens"] for item in fields] == [3, 2, 3, 2]
        assert [item["parse_status"] for item in fields] == [
            "not_applicable",
            "success",
            "not_applicable",
            "success",
        ]
        assert [item["old_logprobs_tokens"] for item in fields] == [3, 2, 3, 2]
        assert all("old_logprobs" not in item for item in fields)
        assert [(group.segment_type, group.total) for group in expanded.telemetry] == [
            (SegmentType.SOLVE, 2),
            (SegmentType.SCORING, 2),
        ]
        assert expanded.missing_pairs == ()

    def test_batch_expansion_records_a_missing_scoring_pair_without_fabricating(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        del extra_fields_list[1]["scoring_trajectory"]
        extra_fields_list[1]["scoring_error"] = "RuntimeError: server unavailable"
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])

        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

        assert expanded.missing_pairs == ("group-1:1",)
        assert expanded.non_tensor_batch["uid"] == [
            "group-1:solve",
            "group-1:scoring",
            "group-1:solve",
        ]
        assert len(expanded.batch["prompts"].data) == 3
        scoring = expanded.non_tensor_batch["segment_fields"][1]
        assert scoring["segment_type"] == "scoring"
        assert scoring["advantage"] == 0.0

    def test_reward_manager_routes_solve_and_scoring_rows_to_their_rewards(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)

        solve_result = asyncio.run(manager.run_single(DualSegmentRolloutFixture().single_row(expanded, 0)))
        scoring_result = asyncio.run(manager.run_single(DualSegmentRolloutFixture().single_row(expanded, 1)))

        assert solve_result["reward_score"] == pytest.approx(1.48)
        solve_info = solve_result["reward_extra_info"]
        assert solve_info["segment_type"] == "solve"
        assert solve_info["effective_tokens"] == 3
        assert solve_info["parse_status"] == "not_applicable"
        assert solve_info["confidence"] == pytest.approx(0.8)
        assert solve_info["advantage"] == pytest.approx(0.3025)
        assert scoring_result["reward_score"] == pytest.approx(0.96)
        scoring_info = scoring_result["reward_extra_info"]
        assert scoring_info["segment_type"] == "scoring"
        assert scoring_info["effective_tokens"] == 2
        assert scoring_info["parse_status"] == "success"
        assert scoring_info["confidence"] == pytest.approx(0.8)
        assert scoring_info["brier_term"] == pytest.approx(0.96)
        assert scoring_info["advantage"] == pytest.approx(0.105)

    def test_invalid_scoring_row_routes_to_zero_reward_and_zero_loss_mask(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])],
            [DualSegmentRolloutFixture().generation(0.8, text="no protocol here")],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)

        result = asyncio.run(manager.run_single(DualSegmentRolloutFixture().single_row(expanded, 1)))

        assert result["reward_score"] == 0.0
        info = result["reward_extra_info"]
        assert info["segment_type"] == "scoring"
        assert info["effective_tokens"] == 0
        assert info["parse_status"] == "failed"
        assert info["failure_reason"] == "missing_analysis"
        assert expanded.batch["attention_mask"].data[1] == [1, 1, 1, 1, 0]
        assert expanded.batch["response_mask"].data[1] == [0, 0, 0]
        assert expanded.batch["loss_mask"].data[1] == [0, 0, 0]

    def test_reward_manager_without_cached_segment_fields_recomputes_the_row(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        data.non_tensor_batch["segment_type"] = ["solve"]
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)

        result = asyncio.run(manager.run_single(data))

        assert result["reward_score"] == pytest.approx(1.48)
        assert result["reward_extra_info"]["segment_type"] == "solve"

    def test_scoring_generation_failure_becomes_a_missing_pair_without_a_scoring_row(self):
        loop, tokenizer = RolloutHarness().make(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [None]
        )
        loop.scoring_generator = FailingScoringGenerator()
        output = asyncio.run(loop.run({}, **DualSegmentRolloutFixture().make_kwargs(0)))
        data = DualSegmentRolloutFixture().make_data_proto([output.extra_fields], [[2, 3, 4]])

        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

        assert expanded.missing_pairs == ("group-1:0",)
        assert expanded.non_tensor_batch["uid"] == ["group-1:solve"]
        assert expanded.non_tensor_batch["segment_type"] == ["solve"]
        assert len(expanded.rows) == 1
        assert expanded.rows[0].segment_type is SegmentType.SOLVE
        # No scoring pair means no confidence, so the solve row keeps the format
        # and outcome terms only; nothing is imputed.
        assert expanded.rows[0].reward == pytest.approx(1.0)
        assert expanded.rows[0].diagnostics.confidence is None
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)
        result = asyncio.run(manager.run_single(DualSegmentRolloutFixture().single_row(expanded, 0)))
        assert result["reward_score"] == pytest.approx(1.0)
        assert result["reward_extra_info"]["segment_type"] == "solve"

    def test_completed_rollout_is_expanded_before_streaming_reward_routing(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])],
            [DualSegmentRolloutFixture().generation(0.8)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(
            extra_fields_list, [[2, 3, 4]]
        )
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)

        worker = DualSegmentAgentLoopWorker(
            expander=DualSegmentBatchExpander(
                tokenizer,
                converter=DualSegmentRolloutFixture().converter(tokenizer),
            ),
            reward_manager=manager,
        )

        outputs = worker.expand_completed_rollout(data)

        assert [output.segment_type.value for output in outputs] == [
            "solve",
            "scoring",
        ]
        assert [output.reward_score for output in outputs] == pytest.approx(
            [1.48, 0.96]
        )
        assert [output.extra_fields["reward_extra_info"]["segment_type"] for output in outputs] == [
            "solve",
            "scoring",
        ]

    def test_tq_writer_keys_and_groups_two_scored_segments(self):
        monkeypatch = self._monkeypatch()
        queue = Queue()
        monkeypatch.setitem(sys.modules, "torch", Torch())
        monkeypatch.setitem(sys.modules, "transfer_queue", queue)
        outputs = [
            ScoredSegmentOutput(
                prompt_ids=[1, 2],
                response_ids=[2, 3, 4],
                response_mask=[1, 1, 1],
                response_logprobs=[-0.1, -0.2, -0.3],
                reward_score=1.48,
                segment_type=SegmentType.SOLVE,
                extra_fields={
                    "global_steps": 7,
                    "min_global_steps": 7,
                    "max_global_steps": 7,
                    "reward_extra_info": {"segment_type": "solve"},
                },
            ),
            ScoredSegmentOutput(
                prompt_ids=[2, 1445],
                response_ids=[20, 21],
                response_mask=[1, 1],
                response_logprobs=[-0.4, -0.5],
                reward_score=0.96,
                segment_type=SegmentType.SCORING,
                extra_fields={
                    "global_steps": 7,
                    "min_global_steps": 7,
                    "max_global_steps": 7,
                    "reward_extra_info": {"segment_type": "scoring"},
                },
            ),
        ]

        result = asyncio.run(
            DualSegmentTransferQueueWriter(
                tensordict_module=SegmentTensorDictAdapter()
            ).write(outputs, DualSegmentRolloutFixture().make_kwargs(0), False)
        )

        assert result == "stored"
        call = queue.calls[0]
        assert call["keys"] == [
            "group-1_solve_0_0",
            "group-1_scoring_0_0",
        ]
        # Pinned ReplayBuffer._materialize_batch selects key.split("_")[0].
        selected = {"group-1"}
        assert [
            key for key in call["keys"] if key.split("_")[0] in selected
        ] == call["keys"]
        # Pinned compute_advantage_for_multi_trajectories parses from the right.
        # The segment belongs to the session namespace, not the output index, so
        # each segment contributes its own final row and row-level GRPO uid.
        sessions = {}
        for row, key in enumerate(call["keys"]):
            uid, session_id, index = key.rsplit("_", 2)
            assert int(index) == 0
            session = f"{uid}_{session_id}"
            sessions.setdefault(session, []).append(row)
        assert sessions == {
            "group-1_solve_0": [0],
            "group-1_scoring_0": [1],
        }
        assert [field["uid"] for field in call["fields"]] == [
            "group-1:solve",
            "group-1:scoring",
        ]
        assert [field["rollout_log_probs"].data for field in call["fields"]] == [
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5],
        ]
        assert [field["rm_scores"].data for field in call["fields"]] == [
            [0, 0, 1.48],
            [0, 0.96],
        ]

    def test_segment_reward_manager_rejects_a_row_without_segment_type(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)

        with pytest.raises(ValueError, match="segment_type"):
            asyncio.run(manager.run_single(data))

    def test_agent_loop_manager_expands_the_generated_batch_into_two_rows_per_rollout(self):
        data, extra_fields_list, tokenizer = DualSegmentRolloutFixture().rollout_data()
        inner = FakeRolloutManager(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        manager = DualSegmentAgentLoopManager(
            inner=inner,
            expander=DualSegmentBatchExpander(
                tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
            ),
            writer=ExpandedBatchWriter(),
        )

        manager.generate_sequences(data)

        assert inner.batches == [data]
        assert len(data.batch["prompts"].data) == 4
        assert list(data.non_tensor_batch["uid"]) == [
            "group-1:solve",
            "group-1:scoring",
            "group-1:solve",
            "group-1:scoring",
        ]
        assert list(data.non_tensor_batch["segment_type"]) == [
            "solve",
            "scoring",
            "solve",
            "scoring",
        ]
        assert list(data.non_tensor_batch["question_group"]) == [
            "group-1",
            "group-1",
            "group-1",
            "group-1",
        ]
        assert list(data.non_tensor_batch["source_rollout_id"]) == [
            "group-1:0",
            "group-1:0",
            "group-1:1",
            "group-1:1",
        ]
        assert list(data.non_tensor_batch["session_id"]) == [0, 0, 1, 1]
        assert data.batch["responses"].data == [
            [2, 3, 4],
            [20, 21, 0],
            [5, 3, 6],
            [20, 21, 0],
        ]
        assert [item["segment_type"] for item in data.non_tensor_batch["segment_fields"]] == [
            "solve",
            "scoring",
            "solve",
            "scoring",
        ]

    def test_agent_loop_manager_keeps_the_health_hook_before_expanding(self):
        data, extra_fields_list, tokenizer = DualSegmentRolloutFixture().rollout_data()
        inner = FakeRolloutManager(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        steps = []
        hook = health.HealthCheckHook.__new__(health.HealthCheckHook)
        hook.run = lambda step: steps.append(step)
        health_proxy = health.HealthAgentLoopManager(
            inner=inner,
            hook=hook,
            schedule=health.HealthSchedule(interval=10),
            step_reader=health.TensorDictStepReader(),
            logger=health.LOGGER,
        )
        manager = DualSegmentAgentLoopManager(
            inner=health_proxy,
            expander=DualSegmentBatchExpander(
                tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
            ),
            writer=ExpandedBatchWriter(),
        )

        manager.generate_sequences(data)

        assert steps == [0]
        assert len(data.batch["prompts"].data) == 4

    def test_agent_loop_manager_create_composes_the_health_proxy_and_expander(self):
        monkeypatch = self._monkeypatch()
        data, extra_fields_list, tokenizer = DualSegmentRolloutFixture().rollout_data()
        inner = FakeRolloutManager(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        proxy = health.HealthAgentLoopManager(
            inner=inner,
            hook=None,
            schedule=health.HealthSchedule(interval=10),
            step_reader=health.TensorDictStepReader(),
            logger=health.LOGGER,
        )
        monkeypatch.setattr(
            health.HealthAgentLoopManager,
            "create",
            classmethod(lambda cls, *args, **kwargs: proxy),
        )
        monkeypatch.setattr(
            VerlTokenizerFactory,
            "create",
            lambda self, config: tokenizer,
        )
        monkeypatch.setenv("CYGNUS_SCORING_ARM", "rubric-rlcr-st")
        monkeypatch.setattr(
            DualSegmentAgentLoopManager,
            "_verl_manager_class",
            staticmethod(lambda: object),
        )

        manager = DualSegmentAgentLoopManager.create(config="verl-config")

        manager.generate_sequences(data)

        assert len(data.batch["prompts"].data) == 2
        assert data.non_tensor_batch["uid"][0] == "group-1"

    def test_agent_loop_manager_records_the_segment_update_seam_evidence_gap(self):
        tmp_path = self._tmp_path()
        data, extra_fields_list, tokenizer = DualSegmentRolloutFixture().rollout_data()
        inner = FakeRolloutManager(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        log = SegmentUpdateTelemetryLog(tmp_path / "segment_update.jsonl")
        manager = DualSegmentAgentLoopManager(
            inner=inner,
            expander=DualSegmentBatchExpander(
                tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
            ),
            writer=ExpandedBatchWriter(),
            update_seam=SegmentLossUpdateSeam(telemetry_log=log),
        )

        manager.generate_sequences(data)

        rows = log.load()
        assert len(rows) == 1
        assert rows[0]["event"] == "expanded_batch"
        assert rows[0]["actor_joint_loss_integration"] == "pilot_validation_required"
        assert rows[0]["evidence_gap"]
        assert rows[0]["rows"] == 4
        assert rows[0]["segments"] == {"solve": 2, "scoring": 2}
        telemetry = {item["segment_type"]: item for item in rows[0]["telemetry"]}
        assert set(telemetry) == {"solve", "scoring"}
        solve = telemetry["solve"]
        assert solve["uid"] == "group-1:solve"
        assert solve["question_group"] == "group-1"
        assert solve["rows"] == 2
        assert solve["effective_tokens"] == 6
        assert solve["reward_mean"] == pytest.approx((1.48 + 0.875) / 2)
        assert solve["advantage_mean"] == pytest.approx(0.0)
        assert solve["nonzero_advantage_proportion"] == pytest.approx(1.0)
        assert solve["unique_confidences"] == 2
        assert solve["accepted"] == 2
        assert solve["parse_failures"] == 0
        assert solve["truncated"] == 0
        scoring = telemetry["scoring"]
        assert scoring["uid"] == "group-1:scoring"
        assert scoring["rows"] == 2
        assert scoring["effective_tokens"] == 4
        assert scoring["reward_mean"] == pytest.approx((0.96 + 0.75) / 2)
        assert scoring["advantage_mean"] == pytest.approx(0.0)
        assert scoring["nonzero_advantage_proportion"] == pytest.approx(1.0)
        assert scoring["unique_confidences"] == 2
        assert scoring["accepted"] == 2
        assert scoring["parse_failures"] == 0
        assert scoring["truncated"] == 0

    def test_verl_rollout_row_models_segment_type_and_keeps_ten_attributes(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        row = VerlRolloutReader(tokenizer).row(DualSegmentRolloutFixture().single_row(expanded, 1)[0], 0)

        assert row.segment_type is SegmentType.SCORING
        assert row.segment_fields["segment_type"] == "scoring"
        assert len(vars(row)) <= 10
        manager = DualSegmentRolloutFixture().segment_manager(tokenizer)
        assert len(vars(manager)) <= 10

    def test_rollout_reader_unwraps_one_row_array_fields(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        item = FakeDataProtoItem(
            batch={},
            non_tensor_batch={
                "uid": SingleRowArray("group-1"),
                "session_id": SingleRowArray(0),
                "global_steps": SingleRowArray(7),
                "extra_info": SingleRowArray({"question": QUESTION}),
                "reward_model": SingleRowArray({"ground_truth": GOLD_ANSWER}),
                "raw_prompt": SingleRowArray([dict(m) for m in RAW_PROMPT]),
                "tool_extra_fields": SingleRowArray(extra_fields_list[0]),
            },
        )

        rollout = DualSegmentRolloutReader().read(item)

        assert rollout.question == QUESTION
        assert rollout.gold_answer == GOLD_ANSWER
        assert rollout.extra_fields["scoring_text"]

    def test_expanded_batch_writer_keeps_long_uids_and_writes_arrays(self):
        monkeypatch = self._monkeypatch()
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        data.non_tensor_batch["uid"] = FakeArray(
            ["group-1", "group-1"], FakeDType("U", 7)
        )
        monkeypatch.setitem(sys.modules, "numpy", FakeNumpy())

        ExpandedBatchWriter().write(data, expanded)

        uid = data.non_tensor_batch["uid"]
        assert isinstance(uid, FakeArray)
        assert uid.dtype is object
        assert list(uid) == [
            "group-1:solve",
            "group-1:scoring",
            "group-1:solve",
            "group-1:scoring",
        ]
        for key in (
            "segment_type",
            "question_group",
            "source_rollout_id",
            "segment_fields",
        ):
            assert isinstance(data.non_tensor_batch[key], FakeArray)
        assert list(data.non_tensor_batch["segment_type"]) == [
            "solve",
            "scoring",
            "solve",
            "scoring",
        ]

    def test_expanded_batch_writer_rejects_a_truncating_array(self):
        monkeypatch = self._monkeypatch()
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        data.non_tensor_batch["uid"] = FakeArray(
            ["group-1"], FakeDType("U", 7)
        )
        monkeypatch.setitem(sys.modules, "numpy", TruncatingNumpy())

        with pytest.raises(ValueError, match="truncated"):
            ExpandedBatchWriter().write(data, expanded)

    def test_expanded_batch_writer_falls_back_to_lists_without_numpy(self):
        monkeypatch = self._monkeypatch()
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)
        monkeypatch.setattr(
            dual_segment_training, "importlib", MissingNumpyImportlib()
        )

        ExpandedBatchWriter().write(data, expanded)

        assert data.non_tensor_batch["uid"] == ["group-1:solve", "group-1:scoring"]
        assert data.non_tensor_batch["segment_type"] == ["solve", "scoring"]

    def test_batch_expansion_preserves_extra_tensor_keys(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4]), DualSegmentRolloutFixture().solve_output([5, 3, 6])],
            [DualSegmentRolloutFixture().generation(0.8), DualSegmentRolloutFixture().generation(0.5)],
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4], [5, 3, 6]])
        data.batch["loss_mask"] = FakeTensor([[1, 1, 1], [1, 1, 1]])
        data.batch["response_mask"] = FakeTensor([[1, 1, 1], [1, 1, 1]])
        data.batch["rollout_log_probs"] = FakeTensor(
            [[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]]
        )
        data.batch["input_ids"] = FakeTensor([[1, 2, 2, 3, 4], [1, 2, 5, 3, 6]])
        data.batch["position_ids"] = FakeTensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])

        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

        assert expanded.batch["loss_mask"].data == [
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 0],
        ]
        assert expanded.batch["response_mask"].data == [
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 0],
        ]
        assert expanded.batch["rollout_log_probs"].data == [
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5, 0.0],
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5, 0.0],
        ]
        assert expanded.batch["input_ids"].data == [
            [1, 2, 2, 3, 4],
            [2, 1445, 20, 21, 0],
            [1, 2, 5, 3, 6],
            [2, 1445, 20, 21, 0],
        ]
        assert expanded.batch["position_ids"].data == [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 0],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 0],
        ]

    def test_agent_loop_manager_expands_extra_tensor_keys(self):
        data, extra_fields_list, tokenizer = DualSegmentRolloutFixture().rollout_data()
        inner = ExtraTensorRolloutManager(
            extra_fields_list, [[2, 3, 4], [5, 3, 6]]
        )
        manager = DualSegmentAgentLoopManager(
            inner=inner,
            expander=DualSegmentBatchExpander(
                tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
            ),
            writer=ExpandedBatchWriter(),
        )

        manager.generate_sequences(data)

        assert data.batch["loss_mask"].data == [
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 1],
            [1, 1, 0],
        ]
        assert data.batch["rollout_log_probs"].data == [
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5, 0.0],
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5, 0.0],
        ]

    def test_segment_fields_does_not_duplicate_old_logprobs(self):
        extra_fields_list, tokenizer = RolloutHarness().extra_fields(
            [DualSegmentRolloutFixture().solve_output([2, 3, 4])], [DualSegmentRolloutFixture().generation(0.8)]
        )
        data = DualSegmentRolloutFixture().make_data_proto(extra_fields_list, [[2, 3, 4]])
        expanded = DualSegmentBatchExpander(
            tokenizer, converter=DualSegmentRolloutFixture().converter(tokenizer)
        ).expand(data)

        solve_fields, scoring_fields = expanded.non_tensor_batch["segment_fields"]
        assert "old_logprobs" not in solve_fields
        assert "old_logprobs" not in scoring_fields
        assert solve_fields["old_logprobs_tokens"] == 3
        assert scoring_fields["old_logprobs_tokens"] == 2
