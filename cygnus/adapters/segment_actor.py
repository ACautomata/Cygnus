"""Framework-facing solve/scoring mini-batch normalization and policy loss.

The pinned verl FSDP engine counts effective tokens once per global
mini-batch. Its micro-batches then call the joint loss with those same global
counts. Keeping the actual tensor computation here makes it executable with
real torch without pretending that a local test exercised Ray or FSDP.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
from typing import Any, Mapping, Sequence

from cygnus.adapters.segment_loss_update import SegmentUpdateTelemetryLog

SEGMENT_TYPES = ("solve", "scoring")
SEGMENT_LOSS_MODE = "joint_token_mean"
SEGMENT_LOSS_MODE_ENV = "CYGNUS_SEGMENT_LOSS_MODE"
SCORING_LOSS_WEIGHT_ENV = "CYGNUS_SCORING_LOSS_WEIGHT"


class SegmentMiniBatchNormalizer:
    """Compute the two global mini-batch token denominators before splitting."""

    def prepare(self, data: Any, dp_group: Any) -> None:
        if os.environ.get(SEGMENT_LOSS_MODE_ENV) != SEGMENT_LOSS_MODE:
            return
        if "segment_type" not in data:
            raise ValueError("joint_token_mean requires per-row segment_type in FSDP")
        segment_types = self.segment_types(data)
        loss_mask = data["loss_mask"]
        torch = importlib.import_module("torch")
        counts = []
        for segment_type in SEGMENT_TYPES:
            rows = torch.tensor(
                [item == segment_type for item in segment_types],
                dtype=torch.bool,
                device=loss_mask.device,
            )
            counts.append((loss_mask * rows.unsqueeze(-1)).sum())
        global_counts = torch.stack(counts).to(dtype=torch.int64)
        torch.distributed.all_reduce(
            global_counts,
            op=torch.distributed.ReduceOp.SUM,
            group=dp_group,
        )
        NonTensorData = getattr(
            importlib.import_module("tensordict"), "NonTensorData"
        )
        data["segment_batch_num_tokens"] = NonTensorData(
            tuple(global_counts.tolist()), batch_size=[]
        )

    @staticmethod
    def segment_types(data: Any) -> list[str]:
        value = data.get("segment_type")
        if value is None:
            raise ValueError("joint_token_mean requires per-row segment_type")
        if hasattr(value, "tolist"):
            value = value.tolist()
        result = [str(item) for item in value]
        unknown = sorted(set(result) - set(SEGMENT_TYPES))
        if unknown:
            raise ValueError(f"unsupported segment_type values: {unknown}")
        return result


class DirectSegmentGradientEvidence:
    """Accumulate segment gradients without changing the joint update.

    The FSDP patch invokes ``observe`` before each ordinary joint backward,
    then ``restore`` so that backward sees exactly the gradients it would have
    seen without the pilot. The two observed gradient sets are accumulated in
    gradient space across micro-batches; only their final norms are reported.
    """

    SCOPE = "pre_clip_full_parameter_microbatch_accumulated"

    def __init__(self) -> None:
        self._parameters = []
        self._original = []
        self._gradients = {segment_type: [] for segment_type in SEGMENT_TYPES}
        self._loss_values = {segment_type: [] for segment_type in SEGMENT_TYPES}
        self._input_metrics = []

    def observe(
        self,
        parameters: Sequence[Any],
        *,
        solve_loss: Any,
        scoring_loss: Any,
        input_metrics: Mapping[str, Any] | None = None,
        gradient_parameters: Sequence[Any] | None = None,
        gradient_shards: Sequence[Any] | None = None,
    ) -> None:
        """Retain both local gradients while leaving the live graph intact."""
        self._parameters = list(parameters)
        self._original = [parameter.grad for parameter in self._parameters]
        gradient_parameters = list(gradient_parameters or self._parameters)
        if gradient_shards is not None:
            gradient_shards = list(gradient_shards)
            if len(gradient_shards) != len(gradient_parameters):
                raise ValueError("ST gradient shard mapping must cover every input")
        losses = (solve_loss, scoring_loss)
        if any(not loss.requires_grad or loss.grad_fn is None for loss in losses):
            raise ValueError("ST direct gradient evidence requires live loss graphs")
        self._input_metrics.append(dict(input_metrics or {}))
        for segment_type, loss in zip(SEGMENT_TYPES, losses, strict=True):
            # FSDP2 no-sync backward stores the full gradient in its private
            # accumulation buffer. A real backward is required: autograd.grad
            # skips the post-backward hook that reshards the parameters, so two
            # segment passes plus the joint backward exhaust device memory.
            # Observation snapshots and restores that private state around
            # each pass, leaving the shared joint backward unchanged.
            if gradient_shards is not None:
                gradients = self._observe_fsdp(loss, gradient_shards)
            else:
                gradients = self._observe_plain(loss, gradient_parameters)
            self._accumulate(segment_type, gradients)
            self._loss_values[segment_type].append(float(loss.detach().item()))

    @staticmethod
    def _observe_plain(
        loss: Any,
        gradient_parameters: Sequence[Any],
    ) -> list[Any]:
        original = [parameter.grad for parameter in gradient_parameters]
        try:
            for parameter in gradient_parameters:
                parameter.grad = None
            loss.backward(retain_graph=True)
            return [parameter.grad for parameter in gradient_parameters]
        finally:
            for parameter, gradient in zip(
                gradient_parameters, original, strict=True
            ):
                parameter.grad = gradient

    @staticmethod
    def _observe_fsdp(loss: Any, gradient_shards: Sequence[Any]) -> list[Any]:
        states = [shard.snapshot() for shard in gradient_shards]
        try:
            for shard in gradient_shards:
                shard.clear()
            loss.backward(retain_graph=True)
            gradients = []
            for shard in gradient_shards:
                gradient = shard.read()
                gradients.append(
                    None if gradient is None else shard.map(gradient)
                )
            return gradients
        finally:
            for shard, state in zip(gradient_shards, states, strict=True):
                shard.restore(state)

    def restore(self) -> None:
        """Return every parameter to its pre-observation gradient state."""
        if not self._parameters and not self._original:
            return
        self._restore(self._parameters, self._original)
        self._parameters = []
        self._original = []

    def record(
        self,
        parameters: Sequence[Any],
        *,
        dp_size: int,
        rank: int,
        partition_id: str,
        global_step: int,
    ) -> dict[str, Any]:
        """Measure DP-mean segment gradients and the real joint gradient."""
        torch = importlib.import_module("torch")
        if int(dp_size) < 1:
            raise ValueError("ST gradient evidence requires a positive DP size")
        metrics = {}
        for segment_type in SEGMENT_TYPES:
            gradients = self._gradients[segment_type]
            metrics[f"segment/{segment_type}/gradient_norm"] = self._norm(
                torch,
                gradients,
                dp_size=int(dp_size),
            )
            metrics[f"segment/{segment_type}/gradient_norm_status"] = "available"
        metrics["segment/joint/gradient_norm"] = self._norm(
            torch,
            [parameter.grad for parameter in parameters],
            dp_size=int(dp_size),
        )
        payload = {
            "event": "segment_gradient",
            "scope": self.SCOPE,
            "gradient_aggregation": "microbatch_gradients_summed_before_norm",
            "dp_gradient_aggregation": "mean_before_shard_and_norm",
            "partition_id": partition_id,
            "global_step": int(global_step),
            "dp_size": int(dp_size),
            "rank": int(rank),
            "metrics": metrics,
            "input_metrics": self._input_metrics,
            "loss_values": self._loss_values,
        }
        SegmentUpdateTelemetryLog.from_environment(os.environ).append(payload)
        self._gradients = {segment_type: [] for segment_type in SEGMENT_TYPES}
        self._loss_values = {segment_type: [] for segment_type in SEGMENT_TYPES}
        self._input_metrics = []
        return payload

    def _accumulate(self, segment_type: str, gradients: Sequence[Any]) -> None:
        accumulated = self._gradients[segment_type]
        if not accumulated:
            self._gradients[segment_type] = [
                None if gradient is None else gradient.detach().clone()
                for gradient in gradients
            ]
            return
        if len(accumulated) != len(gradients):
            raise ValueError("ST gradient parameters changed across micro-batches")
        for index, gradient in enumerate(gradients):
            if gradient is None:
                continue
            if accumulated[index] is None:
                accumulated[index] = gradient.detach().clone()
            else:
                accumulated[index].add_(gradient.detach())

    @staticmethod
    def _restore(parameters: Sequence[Any], original: Sequence[Any]) -> None:
        for parameter, gradient in zip(parameters, original, strict=True):
            parameter.grad = gradient

    CHUNK_ELEMENTS = 16 * 1024 * 1024

    @staticmethod
    def _square_sum(torch: Any, tensor: Any) -> Any:
        tensor = tensor.detach()
        if tensor.numel() == 0:
            return tensor.new_zeros((), dtype=torch.float32)
        if tensor.dim() == 0:
            return tensor.float().pow(2).sum()
        row_elements = max(1, tensor[0].numel())
        rows = max(1, DirectSegmentGradientEvidence.CHUNK_ELEMENTS // row_elements)
        total = None
        for start in range(0, tensor.shape[0], rows):
            square = tensor[start:start + rows].float().pow(2).sum()
            total = square if total is None else total + square
        if total is None:
            return tensor.new_zeros((), dtype=torch.float32)
        return total

    @staticmethod
    def _norm(
        torch: Any,
        gradients: Sequence[Any],
        dp_size: int = 1,
    ) -> float:
        squares = []
        for gradient in gradients:
            if gradient is None:
                continue
            if dp_size > 1 and not hasattr(gradient, "full_tensor"):
                raise ValueError(
                    "ST DP gradient evidence requires DTensor gradients; "
                    "a local tensor is not a global norm"
                )
            is_dtensor = hasattr(gradient, "to_local")
            local = gradient.to_local() if is_dtensor else gradient
            if not local.isfinite().all().item():
                raise ValueError("ST segment gradients must be finite")
            # Direct shards may stay on CPU after CPU-offloaded FSDP; sum
            # bounded chunks so a whole shard never needs an accelerator copy.
            square = DirectSegmentGradientEvidence._square_sum(torch, local)
            if is_dtensor:
                # A DTensor full_tensor() gathers the full parameter on every
                # rank; summing those replicas would count each shard twice.
                # DTensor scalar collectives in this pinned runtime are not
                # a portable global-square reduction, so explicitly sum the
                # local shard scalar over the same DP mesh before the root.
                if square.device.type != "cuda":
                    square = square.to("cuda")
                dist = importlib.import_module("torch.distributed")
                dist.all_reduce(
                    square,
                    op=dist.ReduceOp.SUM,
                    group=gradient.device_mesh.get_group(),
                )
            squares.append(square)
        if not squares:
            return 0.0
        norm = float(torch.stack(squares).sum().sqrt().item())
        if not math.isfinite(norm):
            raise ValueError("ST segment gradient norm must be finite")
        return norm


class SegmentGradientPilot:
    """The isolated first-step direct-gradient experiment switch."""

    ENV = "CYGNUS_ST_GRADIENT_PILOT"

    @classmethod
    def enabled(cls, environ: Mapping[str, str], global_step: int) -> bool:
        if environ.get(cls.ENV) != "1":
            return False
        if environ.get(SEGMENT_LOSS_MODE_ENV) != SEGMENT_LOSS_MODE:
            raise ValueError("ST gradient pilot requires joint_token_mean")
        if int(global_step) != 1:
            raise ValueError("ST gradient pilot is restricted to global step 1")
        return True


class SegmentLossTrace:
    """Worker-local switch for retaining terms only during the first pilot."""

    def __init__(self) -> None:
        self.enabled = False

    def activate(self, environ: Mapping[str, str], global_step: int) -> bool:
        self.enabled = SegmentGradientPilot.enabled(environ, global_step)
        return self.enabled


class JointSegmentActorLoss:
    """One shared actor loss with independent segment token normalization."""

    def __init__(
        self,
        normalizer: SegmentMiniBatchNormalizer | None = None,
        metric_module: Any = None,
        trace: SegmentLossTrace | None = None,
    ) -> None:
        self.normalizer = normalizer or SegmentMiniBatchNormalizer()
        self.metric_module = metric_module
        self.trace = trace or SegmentLossTrace()

    def compute(
        self,
        *,
        policy_loss_fn: Any,
        old_log_prob: Any,
        log_prob: Any,
        advantages: Any,
        response_mask: Any,
        segment_types: Sequence[str],
        config: Any,
        rollout_is_weights: Any,
        dp_group: Any,
        metric_aggregation: Any,
    ) -> tuple[Any, dict[str, Any]]:
        torch = importlib.import_module("torch")
        metric_module = self.metric_module or importlib.import_module(
            "verl.utils.metric"
        )
        unknown = sorted(set(segment_types) - set(SEGMENT_TYPES))
        if unknown:
            raise ValueError(f"unsupported segment_type values: {unknown}")
        if len(segment_types) != response_mask.shape[0]:
            raise ValueError("segment_type count must match the micro-batch rows")
        scoring_weight = float(os.environ.get(SCORING_LOSS_WEIGHT_ENV, "1.0"))
        if not math.isfinite(scoring_weight) or scoring_weight < 0.0:
            raise ValueError("scoring loss weight must be non-negative and finite")
        device = response_mask.device
        masks = {}
        for segment_type in SEGMENT_TYPES:
            rows = torch.tensor(
                [item == segment_type for item in segment_types],
                dtype=torch.bool,
                device=device,
            )
            masks[segment_type] = response_mask & rows.unsqueeze(-1)
        global_counts = config.global_batch_info["segment_batch_num_tokens"]
        verl_config = dataclasses.replace(
            config,
            global_batch_info={
                key: value
                for key, value in config.global_batch_info.items()
                if key != "segment_batch_num_tokens"
            },
        )
        results = {}
        for segment_type in SEGMENT_TYPES:
            results[segment_type] = policy_loss_fn(
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                advantages=advantages,
                response_mask=masks[segment_type],
                loss_agg_mode="token-sum",
                config=verl_config,
                rollout_is_weights=rollout_is_weights,
            )
        denominators = self._denominators(global_counts)
        losses = {
            segment_type: results[segment_type][0] / denominators[segment_type]
            for segment_type in SEGMENT_TYPES
        }
        joint_loss = losses["solve"] + scoring_weight * losses["scoring"]
        metrics = {}
        for segment_type in SEGMENT_TYPES:
            # Every DP rank and micro-batch must emit the same keys, even
            # when its segment mask is empty. verl's vanilla PPO defines the
            # empty-mask values as zero; omitting them makes Metric.aggregate_dp
            # see unequal value counts across ranks and aborts actor training.
            for key, value in results[segment_type][1].items():
                name = key.removeprefix("actor/")
                metrics[f"segment/{segment_type}/{name}"] = metric_module.Metric(
                    value=value,
                    aggregation=metric_module.AggregationType.MEAN,
                )
            metrics[f"segment/{segment_type}/loss"] = metric_module.Metric(
                value=losses[segment_type], aggregation=metric_aggregation
            )
            metrics[f"segment/{segment_type}/effective_tokens"] = metric_module.Metric(
                value=int(global_counts[SEGMENT_TYPES.index(segment_type)]),
                aggregation=metric_module.AggregationType.MEAN,
            )
        metrics["segment/joint/scoring_weight"] = metric_module.Metric(
            value=scoring_weight, aggregation=metric_module.AggregationType.MEAN
        )
        if self.trace.enabled:
            # The FSDP patch pops these private entries before normal Metric
            # aggregation. Full runs never retain these autograd terms.
            metrics["segment_gradient_terms"] = losses
            metrics["segment_gradient_inputs"] = self._input_metrics(
                advantages=advantages,
                old_log_prob=old_log_prob,
                log_prob=log_prob,
                masks=masks,
                global_counts=global_counts,
                clip_ratio_low=(
                    config.clip_ratio
                    if config.clip_ratio_low is None
                    else config.clip_ratio_low
                ),
                clip_ratio_high=(
                    config.clip_ratio
                    if config.clip_ratio_high is None
                    else config.clip_ratio_high
                ),
            )
        return joint_loss, metrics

    @staticmethod
    def _input_metrics(
        advantages: Any,
        old_log_prob: Any,
        log_prob: Any,
        masks: Mapping[str, Any],
        global_counts: Sequence[int],
        clip_ratio_low: float,
        clip_ratio_high: float,
    ) -> dict[str, Any]:
        metrics = {}
        log_ratio = (log_prob - old_log_prob).clamp(min=-20.0, max=20.0)
        ratio = log_ratio.exp()
        for index, segment_type in enumerate(SEGMENT_TYPES):
            mask = masks[segment_type].bool()
            segment_advantages = advantages[mask]
            segment_old_log_probs = old_log_prob[mask]
            segment_ratios = ratio[mask]
            clipped = (segment_ratios < 1.0 - clip_ratio_low) | (
                segment_ratios > 1.0 + clip_ratio_high
            )
            metrics[f"segment/{segment_type}/effective_tokens"] = int(global_counts[index])
            metrics[f"segment/{segment_type}/micro_batch_effective_tokens"] = int(mask.sum().item())
            metrics[f"segment/{segment_type}/nonzero_advantage_tokens"] = int(
                (segment_advantages != 0).sum().item()
            )
            metrics[f"segment/{segment_type}/advantage_sum"] = float(
                segment_advantages.sum().item()
            )
            metrics[f"segment/{segment_type}/old_logprob_finite"] = bool(
                segment_old_log_probs.isfinite().all().item()
            )
            metrics[f"segment/{segment_type}/clipped_tokens"] = int(
                clipped.sum().item()
            )
            metrics[f"segment/{segment_type}/clipped_token_fraction"] = (
                float(clipped.float().mean().item())
                if clipped.numel()
                else 0.0
            )
            metrics[f"segment/{segment_type}/min_ratio"] = (
                float(segment_ratios.min().item())
                if segment_ratios.numel()
                else None
            )
            metrics[f"segment/{segment_type}/max_ratio"] = (
                float(segment_ratios.max().item())
                if segment_ratios.numel()
                else None
            )
            metrics[f"segment/{segment_type}/old_logprob_count"] = int(
                segment_old_log_probs.numel()
            )
        return metrics

    @staticmethod
    def _denominators(global_counts: Sequence[int]) -> dict[str, int]:
        if len(global_counts) != len(SEGMENT_TYPES):
            raise ValueError("segment_batch_num_tokens must contain solve and scoring")
        if any(int(value) < 0 for value in global_counts):
            raise ValueError("segment mini-batch token counts must be non-negative")
        return {
            segment_type: max(1, int(global_counts[index]))
            for index, segment_type in enumerate(SEGMENT_TYPES)
        }
