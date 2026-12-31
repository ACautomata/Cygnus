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

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.segment_loss_update import SegmentUpdateTelemetryLog

SEGMENT_TYPES = ("solve", "scoring")
SEGMENT_LOSS_MODE = "joint_token_mean"
SEGMENT_LOSS_MODE_ENV = "CYGNUS_SEGMENT_LOSS_MODE"
SCORING_LOSS_WEIGHT_ENV = "CYGNUS_SCORING_LOSS_WEIGHT"

_DISJOINT_GRADIENT_CONDITIONS = (
    Condition("domain", "Single replica (dp_size = 1), plain tensors only. Excludes averaged FSDP shards."),
    Condition("support", "Equal-length solve and scoring gradients in the same coordinate order with disjoint supports."),
    Condition("joint", "Unit scoring weight with no other gradient terms, so the joint gradient is solve + scoring."),
    Condition("precision", "Finite witnesses with exactly representable float32 coordinates, squares and sums."),
)
_SINGLE_REPLICA_NORM_CONDITIONS = (
    *_DISJOINT_GRADIENT_CONDITIONS,
    Condition("norm", "All three square roots are exact on the disjoint witnesses."),
    Condition("hjoint", "Disjoint supports give jointSquare = (localSolveSquare + localScoringSquare) / 1."),
)
_GRADIENT_NORM_TESTS = (
    "tests/adapters/test_segment_actor.py::TestSegmentActor::test_disjoint_segment_gradient_squares",
    "tests/adapters/test_segment_actor.py::TestSegmentActor::test_chunked_disjoint_segment_gradient_squares",
    "tests/adapters/test_segment_actor.py::TestSegmentActor::test_direct_segment_gradient_norms_measure_real_shared_parameters",
)


class SegmentMiniBatchNormalizer:
    """Compute the two global mini-batch token denominators before splitting."""

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_microbatch_token_mean_invariant",
        ),
        relation=Relation(
            id="training.segment_actor.prepare.segment_microbatch_token_mean_invariant",
            property="Supply a common per-segment denominator before splitting.",
            conditions=(Condition("domain", "joint_token_mean mode, fixed global effective counts."),),
            mapping={
                "left": "first microbatch",
                "right": "remaining microbatch",
                "denominator": "global loss_mask count per segment",
            },
            tests=(
                "tests/adapters/test_segment_actor.py::TestSegmentActor::test_minibatch_preparation_counts_segment_masks_before_microbatch_split",
                "tests/adapters/test_segment_actor.py::TestSegmentActor::test_nontensor_denominators_survive_preparation_and_dp_averaging",
            ),
        ),
    )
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

    The FSDP plugin invokes ``observe`` before each ordinary joint backward,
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
            # A real backward is required: autograd.grad skips the FSDP2
            # post-backward hook that reshards the parameters, so two segment
            # passes plus the joint backward exhaust device memory. Each FSDP
            # gradient shard captures its full gradient leaf hook and clears
            # the leaf before FSDP2 would accumulate it into the shared no-sync
            # buffer, leaving the ordinary joint backward unchanged.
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
        for shard in gradient_shards:
            shard.begin()
        try:
            loss.backward(retain_graph=True)
            # Reduce only after backward, in the deterministic FSDP parameter
            # traversal order. Autograd leaf order can differ across ranks
            # under asynchronous unshard/offload, which deadlocks collectives.
            return [shard.process() for shard in gradient_shards]
        finally:
            for shard in gradient_shards:
                shard.end()

    def restore(self) -> None:
        """Return every parameter to its pre-observation gradient state."""
        if not self._parameters and not self._original:
            return
        self._restore(self._parameters, self._original)
        self._parameters = []
        self._original = []

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_gradient_dp_square_scale",
        ),
        relation=Relation(
            id="training.segment_actor.measure.segment_gradient_dp_square_scale",
            property="The recorded joint norm squared equals the sum of the two recorded segment norms squared.",
            conditions=_SINGLE_REPLICA_NORM_CONDITIONS,
            mapping={
                "dp": "recorded dp_size = 1",
                "localSolveSquare": "metrics['segment/solve/gradient_norm'] ** 2",
                "localScoringSquare": "metrics['segment/scoring/gradient_norm'] ** 2",
                "jointSquare": "metrics['segment/joint/gradient_norm'] ** 2 after joint backward",
            },
            tests=_GRADIENT_NORM_TESTS,
        ),
    )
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
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_disjoint_gradient_square_sum",
        ),
        relation=Relation(
            id="training.segment_actor.square_sum.segment_disjoint_gradient_square_sum",
            property="The chunked sum of squares of the joint tensor equals the two segment sums of squares added together.",
            conditions=_DISJOINT_GRADIENT_CONDITIONS,
            mapping={
                "solve": "flattened solve tensor passed to _square_sum",
                "scoring": "flattened scoring tensor passed to _square_sum",
                "solve.zip scoring": "coordinate pairs whose sums form the joint tensor passed to _square_sum",
            },
            tests=(
                "tests/adapters/test_segment_actor.py::TestSegmentActor::test_chunked_disjoint_segment_gradient_squares",
            ),
        ),
    )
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
    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_gradient_dp_square_scale",
        ),
        relation=Relation(
            id="training.segment_actor.norm.segment_gradient_dp_square_scale",
            property="Squaring the joint gradient norm gives the sum of the two squared segment norms.",
            conditions=_SINGLE_REPLICA_NORM_CONDITIONS,
            mapping={
                "dp": "dp_size = 1 in all three calls",
                "localSolveSquare": "_norm on accumulated solve gradients, squared",
                "localScoringSquare": "_norm on accumulated scoring gradients, squared",
                "jointSquare": "_norm on parameter.grad after joint backward, squared",
            },
            tests=_GRADIENT_NORM_TESTS,
        ),
    )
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

    def enabled(self, environ: Mapping[str, str], global_step: int) -> bool:
        if environ.get(self.ENV) != "1":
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
        self.enabled = SegmentGradientPilot().enabled(environ, global_step)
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

    @check(
        Lean(
            project="cygnus",
            module="Frontier.Audit.SegmentTraining",
            theorem="Frontier.segment_microbatch_numerator_concat",
        ),
        relation=Relation(
            id="training.segment_actor.compute.segment_microbatch_numerator_concat",
            property="Masked token sums add across microbatches before normalization.",
            conditions=(Condition("domain", "Same segment and PPO surrogate, common global normalization."),),
            mapping={
                "left": "first microbatch",
                "right": "remaining microbatch",
            },
            tests=(
                "tests/adapters/test_segment_actor.py::TestSegmentActor::test_unequal_micro_batches_accumulate_one_global_token_mean",
                "tests/adapters/test_segment_actor.py::TestSegmentActor::test_invalid_scoring_rows_add_no_tokens_or_gradient",
            ),
        ),
    )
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
            # The FSDP plugin pops these private entries before normal Metric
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
