"""Post-GRPO observation contracts for the pinned rubric-rlcr-st trainer.

These tests execute Cygnus's observer with real torch and TensorDict. They do
not execute the verl plugin, Ray, TransferQueue or FSDP; that integration remains
server-pilot scope.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")
NonTensorStack = tensordict.NonTensorStack
TensorDict = tensordict.TensorDict

from cygnus.adapters.segment_loss_update import (
    SegmentTqAdvantageRecorder,
    SegmentUpdateTelemetryLog,
    ActorBatchMaterialRecorder,
)

PRODUCTION_PATH = "cygnus/adapters/segment_loss_update.py"

class CompletedGrpoBatch:
    """The exact real-row DataProto view available before actor update."""

    def make(self, rewards=(2.0, 0.96, 0.0, 0.36)):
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
                        "outcome": 1 if segment == "solve" else 0,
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
        for fields_for_row in fields:
            fields_for_row.update(
                {
                    "global_steps": 1,
                    "min_global_steps": 0,
                    "max_global_steps": 0,
                    "raw_prompt": [{"role": "user", "content": "Solve 1 + 1"}],
                    "question": "What is 1 + 1?",
                    "gold_answer": "2",
                }
            )
            fields_for_row["segment_fields"]["scoring_arm"] = "rubric-rlcr-st"
        prompts = [[101, 102, 103], [101, 102, 103], [101, 102, 103], [101, 102, 103]]
        responses = [[11, 12, 13], [21, 22], [31, 32, 33], [41, 42]]
        rollout_log_probs = [[-0.1, -0.2, -0.3], [-0.4, -0.5], [-0.6, -0.7, -0.8], [-0.9, -1.0]]
        old_log_probs = [[-0.11, -0.21, -0.31], [-0.41, -0.51], [-0.61, -0.71, -0.81], [-0.91, -1.01]]
        tensors = {
            "prompts": torch.tensor(prompts),
            "responses": torch.nested.as_nested_tensor(
                [torch.tensor(row) for row in responses], layout=torch.jagged
            ),
            "rollout_log_probs": torch.nested.as_nested_tensor(
                [torch.tensor(row) for row in rollout_log_probs], layout=torch.jagged
            ),
            "old_log_probs": torch.nested.as_nested_tensor(
                [torch.tensor(row) for row in old_log_probs], layout=torch.jagged
            ),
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

    def __init__(self, batch, keys=None, non_tensor_batch=None):
        self.batch = batch
        self.non_tensor_batch = (
            {
                "uid": np.array(list(batch["uid"]), dtype=object)
            }
            if non_tensor_batch is None
            else non_tensor_batch
        )
        self.keys = keys

    def select_idxs(self, indices):
        selected = self.batch[indices]
        return PaddedDataProto(selected, [self.keys[index] for index in indices])


class CompletedActorBatch:
    """Adds real TQ padding after the original GRPO write-back."""

    def make(self):
        real = CompletedGrpoBatch().make()
        selected = real.select_idxs([0, 1])
        batch = torch.cat(
            [selected.batch, selected.batch], dim=0
        ).to_padded_tensor()
        return PaddedDataProto(
            batch,
            real.keys + ["padding-solve", "padding-scoring"],
        )


class RecorderFixture:
    def record(self, tmp_path, batch, gradient_pilot=0, monkeypatch=None):
        log = SegmentUpdateTelemetryLog(
            tmp_path / "segment_update_telemetry.jsonl"
        )
        return SegmentTqAdvantageRecorder(
            telemetry_log=log,
        ).record(
            data=batch,
            batch_keys=batch.keys,
            partition_id="train",
            global_step=7,
        )

    def material(self, tmp_path, batch, gradient_pilot=1):
        log = SegmentUpdateTelemetryLog(
            tmp_path / "segment_update_telemetry.jsonl"
        )
        lengths = (3, 2, 3, 2, 1, 1)
        return ActorBatchMaterialRecorder(
            telemetry_log=log,
            environ={"CYGNUS_ST_GRADIENT_PILOT": str(gradient_pilot)},
            batch_tags=[
                {
                    "global_steps": 1,
                    "min_global_steps": 0,
                    "max_global_steps": 0,
                    "response_len": lengths[i],
                    "prompt_len": 3,
                    "is_padding": i >= 4,
                }
                for i in range(len(batch.keys))
            ],
        ).record(
            data=batch,
            batch_keys=batch.keys,
            partition_id="train",
            global_step=1,
        )


def test_observer_reports_independent_actual_grpo_group_statistics(tmp_path):
    payload = RecorderFixture().record(tmp_path, CompletedGrpoBatch().make())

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


def test_pilot_observer_saves_the_actual_token_level_actor_material(tmp_path):
    material = RecorderFixture().material(
        tmp_path, CompletedGrpoBatch().make(), gradient_pilot=1
    )

    assert material["row_count"] == 4
    assert material["scoring_nonzero_advantage_rows"] == 1
    assert material["invalid_or_truncated_scoring_rows"] == 1
    rows = [
        json.loads(line)
        for line in Path(material["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 4
    scoring = rows[1]
    assert scoring["prompt_token_ids"] == [101, 102, 103]
    assert scoring["response_token_ids"] == [21, 22]
    assert scoring["response_mask"] == [1, 1]
    assert scoring["rollout_log_probs"] == pytest.approx([-0.4, -0.5])
    assert scoring["old_log_probs"] == pytest.approx([-0.41, -0.51])
    assert scoring["advantages"] == pytest.approx([0.3, 0.3])
    assert scoring["generation_steps"] == {
        "global_steps": 1, "min_global_steps": 0, "max_global_steps": 0
    }
    assert scoring["prompt_messages"] == [
        {"role": "user", "content": "Solve 1 + 1"}
    ]
    assert scoring["gold_answer"] == "2"
    assert scoring["question"] == "What is 1 + 1?"
    assert scoring["brier_term"] == pytest.approx(0.36)
    assert rows[3]["response_mask"] == [0, 0]
    assert rows[3]["advantages"] == pytest.approx([0.0, 0.0])
    assert material["path"].endswith("actor-batch-material-step-000001.jsonl")
    saved = [
        json.loads(line)
        for line in Path(material["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert len(saved) == 4
    assert material["row_count"] == 4
    assert saved[1]["response_token_ids"] == [21, 22]
    assert material["old_logprob_source"] == (
        "actor_recomputed_same_initial_checkpoint"
    )
    assert material["scope"] == "post_grpo_pre_actor_update_real_rows"


def test_pilot_material_excludes_real_tq_dp_padding_rows(tmp_path):
    material = RecorderFixture().material(tmp_path, CompletedActorBatch().make())

    rows = [
        json.loads(line)
        for line in Path(material["path"]).read_text().splitlines()
    ]
    assert material["row_count"] == len(rows) == 4
    assert not any("padding" in row["key"] for row in rows)


class NonPrefixPaddingMaterialBatch:
    """TQ actor batch where padding rows sit before and between real rows."""

    def __init__(self):
        self.real_prompts = [
            [101, 102],
            [201, 202, 203, 204, 205],
            [301, 302, 303],
            [401, 402, 403, 404],
        ]
        self.real_keys = [
            "group-a_solve_0_0",
            "group-a_scoring_0_0",
            "group-b_solve_1_0",
            "group-b_scoring_1_0",
        ]
        # Positions 0 and 3 are TQ DP padding; real rows are 1, 2, 4, 5.
        plan = [
            (None, "pad-0", [999], [98, 98]),
            (0, self.real_keys[0], self.real_prompts[0], [11, 12]),
            (1, self.real_keys[1], self.real_prompts[1], [21, 22, 23]),
            (None, "pad-3", [888], [97]),
            (2, self.real_keys[2], self.real_prompts[2], [31]),
            (3, self.real_keys[3], self.real_prompts[3], [41, 42, 43, 44]),
        ]
        keys = []
        tags = []
        prompts = []
        responses = []
        masks = []
        logprobs = []
        rewards = []
        advantages = []
        extras = []
        uids = []
        for position, (real_index, key, prompt, response) in enumerate(plan):
            is_padding = real_index is None
            keys.append(key)
            tags.append(
                {
                    "global_steps": 1,
                    "min_global_steps": 0,
                    "max_global_steps": 0,
                    "prompt_len": len(prompt),
                    "response_len": len(response),
                    "is_padding": is_padding,
                }
            )
            prompts.append(torch.tensor(prompt, dtype=torch.int64))
            responses.append(torch.tensor(response, dtype=torch.int64))
            masks.append(torch.ones(len(response), dtype=torch.int64))
            logprobs.append(torch.full((len(response),), -0.25, dtype=torch.float32))
            score_row = [0.0] * len(response)
            score_row[-1] = 1.5 if not is_padding else -7.0
            rewards.append(torch.tensor(score_row, dtype=torch.float32))
            advantages.append(
                torch.zeros(len(response), dtype=torch.float32)
                if is_padding
                else torch.full((len(response),), 0.5, dtype=torch.float32)
            )
            uids.append(f"uid-{position}")
            segment_type = (
                "padding"
                if is_padding
                else ("scoring" if real_index % 2 else "solve")
            )
            extras.append(
                {
                    "global_steps": 1,
                    "min_global_steps": 0,
                    "max_global_steps": 0,
                    "segment_fields": {
                        "segment_type": segment_type,
                        "question_group": f"qg-{position}",
                        "confidence": 0.5 if segment_type == "scoring" else None,
                        "outcome": 1 if segment_type == "scoring" else None,
                        "accepted": not is_padding,
                        "parse_status": "success",
                        "truncated": False,
                    },
                    "question": f"question-{position}",
                    "gold_answer": f"gold-{position}",
                    "raw_prompt": [{"role": "user", "content": f"raw-{position}"}],
                }
            )
        batch = TensorDict(
            {
                "prompts": torch.nested.as_nested_tensor(prompts, layout=torch.jagged),
                "responses": torch.nested.as_nested_tensor(responses, layout=torch.jagged),
                "response_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged),
                "rollout_log_probs": torch.nested.as_nested_tensor(logprobs, layout=torch.jagged),
                "old_log_probs": torch.nested.as_nested_tensor(logprobs, layout=torch.jagged),
                "advantages": torch.nested.as_nested_tensor(advantages, layout=torch.jagged),
                "rm_scores": torch.nested.as_nested_tensor(rewards, layout=torch.jagged),
                "extra_fields": NonTensorStack(*extras),
                "uid": NonTensorStack(*uids),
            },
            batch_size=[len(plan)],
        ).to_padded_tensor()
        self.data = PaddedDataProto(batch, keys)
        self.tags = tags

    def record(self, tmp_path, tokenizer=None):
        return ActorBatchMaterialRecorder(
            telemetry_log=SegmentUpdateTelemetryLog(tmp_path / "material.jsonl"),
            environ={"CYGNUS_ST_GRADIENT_PILOT": "1"},
            tokenizer=tokenizer,
            batch_tags=self.tags,
        ).record(
            data=self.data,
            batch_keys=self.data.keys,
            partition_id="train",
            global_step=1,
        )


def test_pilot_material_aligns_extra_fields_with_non_prefix_tq_padding(tmp_path):
    fixture = NonPrefixPaddingMaterialBatch()
    material = fixture.record(tmp_path)

    rows = [
        json.loads(line)
        for line in Path(material["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [row["key"] for row in rows] == fixture.real_keys
    assert [row["uid"] for row in rows] == ["uid-1", "uid-2", "uid-4", "uid-5"]
    assert [row["question"] for row in rows] == [
        "question-1", "question-2", "question-4", "question-5"
    ]
    assert [row["gold_answer"] for row in rows] == [
        "gold-1", "gold-2", "gold-4", "gold-5"
    ]
    assert [row["prompt_messages"] for row in rows] == [
        [{"role": "user", "content": "raw-1"}],
        [{"role": "user", "content": "raw-2"}],
        [{"role": "user", "content": "raw-4"}],
        [{"role": "user", "content": "raw-5"}],
    ]
    assert [row["segment_type"] for row in rows] == [
        "solve", "scoring", "solve", "scoring"
    ]
    assert [row["reward"] for row in rows] == pytest.approx([1.5, 1.5, 1.5, 1.5])


def test_pilot_material_trims_padded_prompts_by_tag_prompt_len(tmp_path):
    fixture = NonPrefixPaddingMaterialBatch()
    decoded = []

    def decode(token_ids, skip_special_tokens=False):
        decoded.append(list(token_ids))
        return f"decoded:{list(token_ids)}"

    material = fixture.record(
        tmp_path,
        tokenizer=SimpleNamespace(decode=decode),
    )

    rows = [
        json.loads(line)
        for line in Path(material["path"]).read_text(encoding="utf-8").splitlines()
    ]
    for index, row in enumerate(rows):
        assert row["prompt_token_ids"] == fixture.real_prompts[index]
        assert 0 not in row["prompt_token_ids"]
        assert row["prompt_text"] == f"decoded:{fixture.real_prompts[index]}"


def test_full_run_observer_does_not_materialize_actor_token_payloads(tmp_path):
    payload = RecorderFixture().material(
        tmp_path, CompletedGrpoBatch().make(), gradient_pilot=0
    )

    assert payload["path"] is None
    assert not (tmp_path / "actor-batch-material-step-000001.jsonl").exists()


def test_observer_rejects_a_session_whose_advantage_broadcasts_across_segments(
    tmp_path,
):
    batch = CompletedGrpoBatch().make()
    keys = ["group-1_0_0", "group-1_0_1", "group-1_1_0", "group-1_1_1"]
    batch.keys = keys

    with pytest.raises(ValueError, match="does not isolate"):
        RecorderFixture().record(tmp_path, batch)
