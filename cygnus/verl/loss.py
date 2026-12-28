# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig
from verl.workers.utils.padding import no_padding_2_padding

from cygnus.adapters.segment_actor import (
    JointSegmentActorLoss,
    SegmentMiniBatchNormalizer,
)
from cygnus.verl.integration import SEGMENT_LOSS_TRACE

SEGMENT_LOSS_MODE_ENV = "CYGNUS_SEGMENT_LOSS_MODE"
SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN = "joint_token_mean"


class SegmentPolicy:
    def ppo_loss(
        self, config: ActorConfig, model_output, data: TensorDict, dp_group=None
    ):
        """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        entropy = model_output.get("entropy", None)
        if entropy is not None:
            entropy = no_padding_2_padding(entropy, data)

        # global batch info for loss aggregation
        config.global_batch_info["dp_size"] = data["dp_size"]
        config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
        if "segment_batch_num_tokens" not in data:
            raise ValueError(
                f"{SEGMENT_LOSS_MODE_ENV}={SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN} requires "
                "segment_batch_num_tokens computed by the FSDP mini-batch preparation"
            )
        config.global_batch_info["segment_batch_num_tokens"] = data[
            "segment_batch_num_tokens"
        ]
        config.global_batch_info["global_batch_size"] = data["global_batch_size"]
        config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

        # assumes that if any of the global batch info is set, the policy_loss_fn will
        # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
        # to reflect the mean loss over the global batch
        if (
            data["dp_size"] > 1
            or data["batch_num_tokens"] is not None
            or data["global_batch_size"] is not None
            or config.loss_scale_factor is not None
        ):
            metric_aggregation = AggregationType.SUM
        else:
            metric_aggregation = AggregationType.MEAN

        metrics = {}

        segment_types = SegmentMiniBatchNormalizer.segment_types(data)
        if segment_types is None:
            raise ValueError(
                f"{SEGMENT_LOSS_MODE_ENV}={SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN} requires a per-row "
                "segment_type field in the actor batch"
            )

        # select fields and convert to padded tensor
        fields = ["response_mask", "old_log_probs", "advantages"]
        if "rollout_is_weights" in data:
            fields.append("rollout_is_weights")
        if "ref_log_prob" in data:
            fields.append("ref_log_prob")
        data = data.select(*fields).to_padded_tensor()

        response_mask = data["response_mask"].to(bool)
        # compute policy loss
        old_log_prob = data["old_log_probs"]
        advantages = data["advantages"]
        rollout_is_weights = data.get("rollout_is_weights", None)

        loss_agg_mode = config.loss_agg_mode

        loss_mode = config.policy_loss.get("loss_mode", "vanilla")

        policy_loss_fn = get_policy_loss_fn(loss_mode)
        if loss_agg_mode != "token-mean":
            raise ValueError(
                f"{SEGMENT_LOSS_MODE_ENV}={SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN} fixes loss_agg_mode "
                f"at token-mean, got {loss_agg_mode!r}"
            )
        if loss_mode != "vanilla":
            raise ValueError(
                f"{SEGMENT_LOSS_MODE_ENV}={SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN} supports only the "
                f"vanilla policy loss, got loss_mode={loss_mode!r}"
            )
        pg_loss, segment_metrics = JointSegmentActorLoss(
            trace=SEGMENT_LOSS_TRACE
        ).compute(
            policy_loss_fn=policy_loss_fn,
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=advantages,
            response_mask=response_mask,
            segment_types=segment_types,
            config=config,
            rollout_is_weights=rollout_is_weights,
            dp_group=dp_group,
            metric_aggregation=metric_aggregation,
        )
        metrics.update(segment_metrics)
        metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
        policy_loss = pg_loss

        # agg_loss only accepts the standard aggregation keys; keep the private
        # segment denominators out of its kwargs (as JointSegmentActorLoss does).
        agg_loss_info = {
            key: value
            for key, value in config.global_batch_info.items()
            if key != "segment_batch_num_tokens"
        }

        # add entropy loss
        if entropy is not None:
            entropy_loss = agg_loss(
                loss_mat=entropy,
                loss_mask=response_mask,
                loss_agg_mode=loss_agg_mode,
                **agg_loss_info,
            )
            entropy_coeff = config.entropy_coeff
            policy_loss -= entropy_coeff * entropy_loss
            metrics["actor/entropy_loss"] = Metric(
                value=entropy_loss, aggregation=metric_aggregation
            )

        # add kl loss
        if config.use_kl_loss:
            ref_log_prob = data["ref_log_prob"]
            # compute kl loss
            kld = kl_penalty(
                logprob=log_prob,
                ref_logprob=ref_log_prob,
                kl_penalty=config.kl_loss_type,
            )
            kl_loss = agg_loss(
                loss_mat=kld,
                loss_mask=response_mask,
                loss_agg_mode=config.loss_agg_mode,
                **agg_loss_info,
            )

            policy_loss += kl_loss * config.kl_loss_coef
            metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
            metrics["kl_coef"] = config.kl_loss_coef

        return policy_loss, metrics
