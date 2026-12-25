# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted for Cygnus from verl 88512193 (Apache-2.0).
from __future__ import annotations

import os

import numpy as np
import transfer_queue as tq
from tensordict import TensorDict
from transfer_queue import KVBatchMeta
from verl.protocol import DataProto
from verl.trainer.ppo.ray_trainer import apply_kl_penalty
from verl.trainer.ppo.rollout_corr_helper import (
    compute_rollout_correction_and_add_to_batch,
)
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.workers.utils.padding import response_to_nested

from cygnus.adapters import segment_loss_update


class SegmentTrainer:
    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the advantage of the batch."""
        fields = [
            "uid",
            "response_mask",
            "rm_scores",
            "rollout_log_probs",
            "old_log_probs",
            "ref_log_prob",
            "values",
        ]
        if os.environ.get("CYGNUS_SCORING_ARM") == "rubric-rlcr-st":
            fields.extend(["extra_fields", "prompts", "responses"])
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
        )

        response_mask = data["response_mask"]
        data = DataProto(batch=data.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        data.non_tensor_batch["uid"] = np.array(
            data.batch.pop("uid").tolist(), dtype=object
        )

        # 1. apply kl penalty to rewards
        if self.config.algorithm.use_kl_in_reward:
            data, kl_metrics = apply_kl_penalty(
                data,
                kl_ctrl=self.kl_ctrl_in_reward,
                kl_penalty=self.config.algorithm.kl_penalty,
            )
            metrics.update(kl_metrics)
        else:
            data.batch["token_level_rewards"] = data.batch["token_level_scores"]

        # 2. Compute rollout correction: IS weights, rejection sampling, and metrics
        # Only runs in decoupled mode (computes once per batch using stable π_old)
        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get(
            "bypass_mode", False
        )
        rollout_correction = (
            rollout_corr_config is not None
            and "rollout_log_probs" in data.batch
            and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            data, is_metrics = compute_rollout_correction_and_add_to_batch(
                data, rollout_corr_config
            )
            metrics.update(is_metrics)

        segment_recorder = SegmentTrainer._segment_advantage_recorder(self, batch)
        # 3. compute advantages
        data = compute_advantage_for_multi_trajectories(
            data,
            batch_keys=batch.keys,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get(
                "norm_adv_by_std_in_grpo", True
            ),
            config=self.config.algorithm,
        )

        if segment_recorder is not None:
            segment_recorder.record(
                data=data,
                batch_keys=batch.keys,
                partition_id=batch.partition_id,
                global_step=self.global_steps,
            )

        # 4. write nested advantages and returns back to TransferQueue
        fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            fields.append("token_level_rewards")
        if rollout_correction:
            fields.append("response_mask")
            if "rollout_is_weights" in data.batch:
                fields.append("rollout_is_weights")

        output = {}
        for field in fields:
            output[field] = response_to_nested(data.batch[field], response_mask)
        output = TensorDict(output, batch_size=len(batch))

        batch = tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=output
        )

        return batch

    def _segment_advantage_recorder(self, batch: KVBatchMeta):
        """Observe actual ST GRPO groups without changing their computation."""
        if batch.partition_id != "train":
            return None
        if os.environ.get("CYGNUS_SCORING_ARM") != "rubric-rlcr-st":
            return None
        if os.environ.get("CYGNUS_SEGMENT_LOSS_MODE") != "joint_token_mean":
            raise ValueError(
                "rubric-rlcr-st requires joint_token_mean for TQ GRPO telemetry"
            )
        return segment_loss_update.SegmentTqAdvantageRecorder.from_environment(
            os.environ
        )

    def _record_st_actor_batch_material(self, batch: KVBatchMeta) -> None:
        """Observe the actual post-GRPO actor inputs before the shared update."""
        if batch.partition_id != "train":
            return
        if os.environ.get("CYGNUS_SCORING_ARM") != "rubric-rlcr-st":
            return
        if os.environ.get("CYGNUS_ST_GRADIENT_PILOT") != "1":
            return
        if self.global_steps != 1:
            return
        fields = [
            "uid",
            "extra_fields",
            "prompts",
            "responses",
            "advantages",
            "rollout_log_probs",
            "old_log_probs",
            "rm_scores",
            "response_mask",
        ]
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
        )
        data = DataProto(batch=data.to_padded_tensor())
        data.non_tensor_batch["uid"] = np.array(
            data.batch.pop("uid").tolist(), dtype=object
        )
        rollout_config = self.config.actor_rollout_ref.rollout
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        recorder = segment_loss_update.ActorBatchMaterialRecorder(
            telemetry_log=segment_loss_update.SegmentUpdateTelemetryLog.from_environment(
                os.environ
            ),
            environ=os.environ,
            tokenizer=self.tokenizer,
            batch_tags=batch.tags,
            bypass_recomputing_logprobs=bool(
                rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
            ),
            training_provenance={
                "temperature": float(rollout_config.temperature),
                "top_p": float(rollout_config.top_p),
                "seed": int(rollout_config.seed),
                "max_response_tokens": int(self.config.data.max_response_length),
                "source_model_path": str(self.config.actor_rollout_ref.model.path),
                "source_revision": os.environ.get("CYGNUS_SOURCE_REVISION", ""),
            },
        )
        summary = recorder.record(
            data=data,
            batch_keys=batch.keys,
            partition_id=batch.partition_id,
            global_step=self.global_steps,
        )
        if not summary["path"]:
            raise ValueError("ST pilot did not save its pre-actor batch material")
