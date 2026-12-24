"""Post-GRPO observation contracts for the pinned rubric-rlcr-st trainer.

These tests execute Cygnus's observer with real torch and TensorDict. They do
not execute patched verl, Ray, TransferQueue or FSDP; that integration remains
server-pilot scope.
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")
NonTensorStack = tensordict.NonTensorStack
TensorDict = tensordict.TensorDict

from cygnus.adapters.segment_loss_update import (
    SegmentTqAdvantageRecorder,
    SegmentUpdateTelemetryLog,
)

PATCH = (
    Path(__file__).resolve().parents[2]
    / "patches/verl/0008-dual-segment-tq-rollout.patch"
)

PRODUCTION_PATH = "cygnus/adapters/segment_loss_update.py"

class CompletedGrpoBatch:
    """The exact DataProto view available after the pinned GRPO call."""

    @staticmethod
    def make(rewards=(2.0, 0.96, 0.0, 0.36)):
        keys = [
            "group-1_solve_0_0",
            "group-1_scoring_0_0",
            "group-1_solve_1_0",
            "group-1_scoring_1_0",
        ]
        uids = [
            "group-1:solve",
            "group-1:scoring",
            "group-1:solve",
            "group-1:scoring",
        ]
        types = ["solve", "scoring", "solve", "scoring"]
        fields = []
        for index, (reward, segment) in enumerate(zip(rewards, types)):
            accepted = index != 3 or segment == "solve"
            fields.append(
                {
                    "segment_fields": {
                        "question_group": "group-1",
                        "segment_type": segment,
                        "confidence": 0.8 if index == 1 else None,
                        "accepted": accepted,
                        "parse_status": "success" if accepted else "failed",
                        "failure_reason": None if accepted else "missing_analysis",
                        "truncated": False,
                        "reward": reward,
                    }
                }
            )
        masks = [[1, 1, 1], [1, 1], [1, 1, 1], [0, 0]]
        advantages = [[1.0] * 3, [0.3] * 2, [-1.0] * 3, [0.0] * 2]
        tensors = {
            "uid": NonTensorStack(*uids),
            "extra_fields": NonTensorStack(*fields),
            "response_mask": torch.nested.as_nested_tensor(
                [torch.tensor(row) for row in masks], layout=torch.jagged
            ),
            "rm_scores": torch.nested.as_nested_tensor(
                [torch.tensor([0.0] * (len(masks[i]) - 1) + [reward])
                 for i, reward in enumerate(rewards)], layout=torch.jagged
            ),
            "advantages": torch.nested.as_nested_tensor(
                [torch.tensor(row) for row in advantages], layout=torch.jagged
            ),
        }
        batch = TensorDict(tensors, batch_size=[4]).to_padded_tensor()
        return PaddedDataProto(batch, keys)


class PaddedDataProto:
    """Minimal DataProto boundary for the fields the observer actually reads."""

    def __init__(self, batch, keys):
        self.batch = batch
        self.non_tensor_batch = {
            "uid": np.array(list(batch["uid"]), dtype=object)
        }
        self.keys = keys


class RecorderFixture:
    @staticmethod
    def record(tmp_path, batch):
        log = SegmentUpdateTelemetryLog(
            tmp_path / "segment_update_telemetry.jsonl"
        )
        return SegmentTqAdvantageRecorder(telemetry_log=log).record(
            data=batch,
            batch_keys=batch.keys,
            partition_id="train",
            global_step=7,
        )


def test_observer_reports_independent_actual_grpo_group_statistics(tmp_path):
    payload = RecorderFixture.record(tmp_path, CompletedGrpoBatch.make())

    assert payload["event"] == "grpo_advantage"
    assert payload["partition_id"] == "train"
    assert payload["global_step"] == 7
    groups = {row["uid"]: row for row in payload["groups"]}
    assert set(groups) == {"group-1:solve", "group-1:scoring"}
    assert groups["group-1:solve"]["reward_mean"] == pytest.approx(1.0)
    assert groups["group-1:solve"]["advantage_mean"] == pytest.approx(0.0)
    assert groups["group-1:scoring"]["reward_mean"] == pytest.approx(0.66)
    assert groups["group-1:scoring"]["nonzero_advantage_proportion"] == 0.5
    assert groups["group-1:scoring"]["accepted"] == 1
    assert groups["group-1:scoring"]["parse_failures"] == 1
    assert groups["group-1:scoring"]["effective_tokens"] == 2
    assert groups["group-1:scoring"]["unique_confidences"] == 1


def test_observer_rejects_a_session_whose_advantage_broadcasts_across_segments(
    tmp_path,
):
    batch = CompletedGrpoBatch.make()
    keys = ["group-1_0_0", "group-1_0_1", "group-1_1_0", "group-1_1_1"]
    batch.keys = keys

    with pytest.raises(ValueError, match="does not isolate"):
        RecorderFixture.record(tmp_path, batch)


def test_pinned_trainer_observes_after_original_grpo_without_replacing_it():
    patch = PATCH.read_text(encoding="utf-8")

    assert "verl/trainer/ppo/v1/trainer_base.py" in patch
    assert "SegmentTqAdvantageRecorder.from_environment" in patch
    assert 'fields.append("extra_fields")' in patch
    st_condition = patch.index(
        '+        if os.environ.get("CYGNUS_SCORING_ARM") == "rubric-rlcr-st":'
    )
    fields = patch.index('+            fields.append("extra_fields")')
    factory = patch.index(
        "+        segment_recorder = self._segment_advantage_recorder(batch)"
    )
    original = patch.index(" data = compute_advantage_for_multi_trajectories(")
    record = patch.index("+            segment_recorder.record(")
    write_back = patch.index(
        " # 4. write nested advantages and returns back to TransferQueue"
    )
    assert st_condition < fields < factory < original < record < write_back
    assert "compute_advantage_for_multi_trajectories = " not in patch


def test_st_actor_update_passes_its_real_global_step_to_the_gradient_pilot():
    patch = PATCH.read_text(encoding="utf-8")

    assignment = patch.index(
        '+            extra_info["global_steps"] = self.global_steps'
    )
    condition = patch.rindex(
        '+        if os.environ.get("CYGNUS_SCORING_ARM") == "rubric-rlcr-st":',
        0,
        assignment,
    )
    update = patch.index(" batch.extra_info.update(extra_info)", assignment)
    actor_call = patch.index(
        " output: TensorDict = self.actor_rollout_wg.update_actor(batch)",
        update,
    )
    assert condition < assignment < update < actor_call
