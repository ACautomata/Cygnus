"""Executable Cygnus-side contracts for the pinned verl TQ integration.

These tests execute the production adapter with real torch and TensorDict.
The worker import regression executes the complete pinned external source with
real Ray. TransferQueue service and FSDP update remain server-pilot scope.
"""

import tempfile
import unittest
import asyncio
import sys
import types
from pathlib import Path

import pytest

ray = pytest.importorskip("ray")

torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")
NonTensorStack = tensordict.NonTensorStack
TensorDict = tensordict.TensorDict

from cygnus.verl import integration
from cygnus.adapters.dual_segment_training import (
    DualSegmentAgentLoopWorker,
    DualSegmentAgentLoopManager,
    DualSegmentBatchExpander,
    DualSegmentTransferQueueWriter,
)
from tests.adapters.test_dual_segment_training import (
    GOLD_ANSWER,
    QUESTION,
    DualSegmentRolloutFixture,
    RolloutHarness,
)

PRODUCTION_PATH = "cygnus/adapters/dual_segment_training.py"

class TqRolloutData:
    """DataProto boundary backed by real torch and TensorDict."""

    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch

    def __len__(self):
        return self.batch.batch_size[0]

    def __getitem__(self, index):
        return TqRolloutRow(
            batch=self.batch[index],
            non_tensor_batch={
                key: value[index]
                for key, value in self.non_tensor_batch.items()
            },
        )


class TqRolloutRow:
    """The one-row view consumed by the rollout reader."""

    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch


class RecordingTransferQueue:
    """In-memory asynchronous TransferQueue boundary."""

    def __init__(self):
        self.calls = []

    async def async_kv_batch_put(self, **kwargs):
        self.calls.append(kwargs)
        return "stored"


class TensorDictBatchFactory:
    """The pinned verl list-of-dicts conversion, using the installed library."""

    def list_of_dict_to_tensordict(self, fields):
        keys = fields[0].keys()
        columns = {key: [field[key] for field in fields] for key in keys}
        values = {}
        for key, rows in columns.items():
            if all(isinstance(row, torch.Tensor) for row in rows):
                values[key] = (
                    torch.stack(rows)
                    if all(row.shape == rows[0].shape for row in rows)
                    else torch.nested.as_nested_tensor(rows, layout=torch.jagged)
                )
            else:
                values[key] = NonTensorStack(*rows)
        return TensorDict(values, batch_size=[len(fields)])


class CompletedTqRollout:
    """Drive one completed dual-segment rollout through the public adapter."""

    def __init__(self, scoring_text=None):
        generation = DualSegmentRolloutFixture().generation(0.8)
        if scoring_text is not None:
            generation = DualSegmentRolloutFixture().generation(
                0.8, text=scoring_text
            )
        self.output = DualSegmentRolloutFixture().solve_output([2, 3, 4])
        fields, tokenizer = RolloutHarness().extra_fields(
            [self.output], [generation]
        )
        self.output.extra_fields = fields[0]
        self.queue = RecordingTransferQueue()
        self.worker = DualSegmentAgentLoopWorker(
            expander=DualSegmentBatchExpander(
                tokenizer,
                converter=DualSegmentRolloutFixture().converter(tokenizer),
            ),
            reward_manager=DualSegmentRolloutFixture().segment_manager(tokenizer),
            writer=DualSegmentTransferQueueWriter(
                tensordict_module=TensorDictBatchFactory(), queue=self.queue
            ),
            protocol_module=type("Protocol", (), {"DataProto": TqRolloutData}),
        )

    def run(self):
        return self.run_with(DualSegmentRolloutFixture().make_kwargs(0))

    def run_with(self, kwargs):
        return asyncio.run(self.worker.postprocess(self.output, kwargs, False))


class NestedTensorRows:
    """Read ragged rows without converting through a lossy list API."""

    def read(self, value):
        return [row.tolist() for row in value.unbind()]


class TestDualSegmentTqPlugin(unittest.TestCase):

    def test_completed_rollout_writes_replayable_real_tensordict_segments(self):
        rollout = CompletedTqRollout()

        assert rollout.run() == "stored"
        call = rollout.queue.calls[0]
        assert call["keys"] == ["group-1_solve_0_0", "group-1_scoring_0_0"]
        fields = call["fields"]
        assert isinstance(fields, TensorDict)
        assert list(fields["uid"]) == ["group-1:solve", "group-1:scoring"]
        assert list(fields["segment_type"]) == ["solve", "scoring"]
        saved = list(fields["extra_fields"])[0]
        assert saved["question"] == QUESTION
        assert saved["gold_answer"] == GOLD_ANSWER
        assert saved["raw_prompt"][0]["role"] == "system"
        assert NestedTensorRows().read(fields["responses"]) == [[2, 3, 4], [20, 21]]
        assert NestedTensorRows().read(fields["rollout_log_probs"]) == [
            pytest.approx([-0.1, -0.2, -0.3]),
            pytest.approx([-0.4, -0.5]),
        ]
        assert NestedTensorRows().read(fields["response_mask"]) == [[1, 1, 1], [1, 1]]
        assert NestedTensorRows().read(fields["loss_mask"]) == [[1, 1, 1], [1, 1]]
        assert NestedTensorRows().read(fields["rm_scores"]) == [
            pytest.approx([0.0, 0.0, 1.48]),
            pytest.approx([0.0, 0.96]),
        ]
        assert NestedTensorRows().read(fields["position_ids"]) == [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3],
        ]

        # Exact selection and session parsing rules from the pinned revision.
        assert all(key.split("_")[0] == "group-1" for key in call["keys"])
        sessions = {key.rsplit("_", 2)[0] + "_" + key.rsplit("_", 2)[1]
                    for key in call["keys"]}
        assert sessions == {"group-1_solve_0", "group-1_scoring_0"}

    def test_dual_segments_preserve_the_rollout_generation_steps_in_tq_tags(self):
        rollout = CompletedTqRollout()
        rollout.output.extra_fields.update(
            {"global_steps": 5, "min_global_steps": 3, "max_global_steps": 5}
        )

        rollout.run()

        tags = rollout.queue.calls[0]["tags"]
        assert [tag["global_steps"] for tag in tags] == [7, 7]
        assert [tag["min_global_steps"] for tag in tags] == [3, 3]
        assert [tag["max_global_steps"] for tag in tags] == [5, 5]

    def test_dual_segments_reject_missing_behavior_generation_steps_before_tq_write(self):
        rollout = CompletedTqRollout()
        del rollout.output.extra_fields["global_steps"]

        with pytest.raises(ValueError, match="behavior-policy generation steps"):
            rollout.run()

        assert rollout.queue.calls == []

    def test_invalid_scoring_retains_tokens_but_masks_reward_and_loss(self):
        rollout = CompletedTqRollout(scoring_text="no protocol here")

        rollout.run()
        fields = rollout.queue.calls[0]["fields"]

        assert NestedTensorRows().read(fields["responses"])[1] == [20, 21]
        assert NestedTensorRows().read(fields["response_mask"])[1] == [0, 0]
        assert NestedTensorRows().read(fields["loss_mask"])[1] == [0, 0]
        assert NestedTensorRows().read(fields["attention_mask"])[1] == [1, 1, 1, 1]
        assert NestedTensorRows().read(fields["rm_scores"])[1] == [0.0, 0.0]
        info = list(fields["extra_fields"])[1]["reward_extra_info"]
        assert info["failure_reason"] == "missing_analysis"

    def test_missing_scoring_pair_fails_before_writing_an_outcome_only_solve_row(self):
        rollout = CompletedTqRollout()
        del rollout.output.extra_fields["scoring_trajectory"]
        rollout.output.extra_fields["scoring_error"] = "server unavailable"

        with pytest.raises(ValueError, match="missing scoring"):
            rollout.run()

        assert rollout.queue.calls == []


class TqWorkerSource:
    """Load the complete pinned verl worker module."""

    PINNED_VERL = "88512193628b95f24916c0898d51a8a877d09203"
    ORIGINAL = (
        Path(__file__).resolve().parents[1]
        / "fixtures/verl/agent_loop_tq.py.txt"
    )
    path = ORIGINAL
    source = ORIGINAL.read_text(encoding="utf-8")

    def namespace(self, monkeypatch):
        agent_loop = types.ModuleType("verl.experimental.agent_loop")
        agent_loop.AgentLoopWorker = type("AgentLoopWorker", (), {})
        agent_loop.AgentLoopManager = type("AgentLoopManager", (), {})
        agent_loop.AgentLoopOutput = object
        agent_loop.get_trajectory_info = object()
        ray_utils = types.ModuleType("verl.utils.ray_utils")
        ray_utils.auto_await = lambda method: method
        tensordict_utils = types.ModuleType("verl.utils.tensordict_utils")
        tensordict_utils.list_of_dict_to_tensordict = object()
        queue = types.ModuleType("transfer_queue")
        queue.init = lambda: None
        modules = {
            "transfer_queue": queue,
            "verl": types.ModuleType("verl"),
            "verl.experimental": types.ModuleType("verl.experimental"),
            "verl.experimental.agent_loop": agent_loop,
            "verl.utils": types.ModuleType("verl.utils"),
            "verl.utils.ray_utils": ray_utils,
            "verl.utils.tensordict_utils": tensordict_utils,
        }
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        namespace = {"__name__": "agent_loop_tq"}
        exec(compile(self.source, str(self.path), "exec"), namespace)
        return namespace


class TestDualSegmentTqPlugin2(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def test_plugin_tq_worker_composes_st_postprocess_without_actor_inheritance(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        tree = TqWorkerSource()

        namespace = tree.namespace(monkeypatch)

        worker = namespace["AgentLoopWorkerTQ"]
        integration.CygnusPlugin.worker(types.SimpleNamespace(**namespace))
        assert worker is namespace["AgentLoopWorkerTQ"]

        manager_module = types.ModuleType("verl.trainer.ppo.v1.agent_loop_tq")
        manager_module.AgentLoopManagerTQ = namespace["AgentLoopManagerTQ"]
        monkeypatch.setitem(
            sys.modules, "verl.trainer.ppo.v1.agent_loop_tq", manager_module
        )
        assert (
            DualSegmentAgentLoopManager._verl_manager_class()
            is namespace["AgentLoopManagerTQ"]
        )


class RecordingDualSegmentAdapter:
    """Observe the composition boundary without starting TransferQueue."""

    calls = []

    @classmethod
    def from_verl(cls, worker):
        return cls()

    async def postprocess(self, output, kwargs, validate):
        self.calls.append((output, dict(kwargs), validate))
        return "stored"


class TestDualSegmentTqPlugin3(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def test_plugin_worker_keeps_legacy_path_and_delegates_only_explicit_st(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        tree = TqWorkerSource()
        namespace = tree.namespace(monkeypatch)
        implementation = namespace[
            "AgentLoopWorkerTQ"
        ].__ray_metadata__.modified_class
        worker = object.__new__(implementation)
        monkeypatch.delenv("CYGNUS_SCORING_ARM", raising=False)
        result = asyncio.run(
            implementation._agent_loop_postprocess(
                worker, [], False, uid="legacy", session_id=0
            )
        )

        assert result is None

        RecordingDualSegmentAdapter.calls = []
        monkeypatch.setenv("CYGNUS_SCORING_ARM", "rubric-rlcr-st")
        monkeypatch.setattr(integration, "DualSegmentAgentLoopWorker", RecordingDualSegmentAdapter)
        integration.CygnusPlugin.worker(types.SimpleNamespace(**namespace))
        output = object()
        result = asyncio.run(
            implementation._agent_loop_postprocess(
                worker, output, False, uid="group", session_id=0
            )
        )

        assert result == "stored"
        assert RecordingDualSegmentAdapter.calls == [
            (output, {"uid": "group", "session_id": 0}, False)
        ]


class StrictDataProto:
    """The pinned DataProto non-tensor contract at the production boundary."""

    def __init__(self, batch, non_tensor_batch):
        numpy = pytest.importorskip("numpy")

        for key, value in non_tensor_batch.items():
            assert isinstance(value, numpy.ndarray), key
            assert value.shape == (1,), (key, value.shape)
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch

    def __len__(self):
        return 1

    def __getitem__(self, index):
        assert index == 0
        return TqRolloutRow(
            batch=self.batch[index],
            non_tensor_batch={
                key: value[index]
                for key, value in self.non_tensor_batch.items()
            },
        )


class TestDualSegmentTqPlugin4(unittest.TestCase):

    def test_rollout_input_uses_one_row_object_arrays_at_the_dataproto_seam(self):
        rollout = CompletedTqRollout()
        rollout.worker.protocol_module = type(
            "Protocol", (), {"DataProto": StrictDataProto}
        )
        kwargs = DualSegmentRolloutFixture().make_kwargs(0)
        kwargs["reward_model"] = {"style": "rule", "ground_truth": "7"}

        data = rollout.worker._rollout_data(rollout.output, kwargs)

        assert data.non_tensor_batch["uid"].tolist() == ["group-1"]
        assert data.non_tensor_batch["session_id"].tolist() == [0]
        assert data.non_tensor_batch["tool_extra_fields"].item() == rollout.output.extra_fields
        assert data[0].non_tensor_batch["reward_model"] == {
            "style": "rule", "ground_truth": "7"
        }
