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
from contextlib import nullcontext
from typing import Callable

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    _chunk_with_empty,
    _from_local_no_grad,
)
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.workers.engine.utils import postprocess_batch_func, prepare_micro_batches

from cygnus.adapters.segment_actor import (
    DirectSegmentGradientEvidence,
    SegmentGradientPilot,
    SegmentMiniBatchNormalizer,
)
from cygnus.verl.integration import SEGMENT_LOSS_TRACE


class FSDPDirectGradientShard:
    """Capture one segment's full gradient during FSDP2 no-sync backward."""

    CHUNK_ELEMENTS = 16 * 1024 * 1024

    def __init__(self, fsdp_param, dp_group, dp_size):

        self._fsdp_param = fsdp_param
        self._dp_group = dp_group
        self._dp_size = int(dp_size)
        self._chunk = _chunk_with_empty
        self._from_local = _from_local_no_grad
        self._handle = None
        self._captured = None

    def begin(self):
        if self._handle is not None:
            raise ValueError("ST gradient capture is already active")
        self._captured = None
        self._handle = (
            self._fsdp_param.unsharded_param.register_post_accumulate_grad_hook(
                self._capture
            )
        )

    def end(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._captured = None

    def process(self):
        """Average the captured shard in deterministic parameter order."""
        captured = self._captured
        self._captured = None
        if captured is None:
            return None
        return self.map(captured)

    def _capture(self, parameter):
        gradient = parameter.grad
        if gradient is None:
            return
        # Clear the unsharded leaf gradient before FSDP2's post-backward
        # would add this observation into its shared no-sync accumulation
        # buffer (as a full float32 copy) or reduce-scatter it. The ordinary
        # joint backward therefore keeps the exact stock accumulation state.
        parameter.grad = None
        gradient = self._fsdp_param._get_grad_inner_tensor(gradient)
        # No collective here: autograd leaf order can differ across ranks
        # with asynchronous unshard/offload, which deadlocks NCCL collectives.
        # Move the full gradient off the device instead and reduce later in
        # the deterministic FSDP parameter traversal order.
        detached = gradient.detach().to(device="cpu", copy=True)
        if self._captured is None:
            self._captured = detached
        else:
            self._captured += detached

    def map(self, gradient):
        fsdp_param = self._fsdp_param
        if fsdp_param.is_dtensor:
            raise ValueError(
                "ST gradient pilot currently requires plain FSDP2, not FSDP+TP"
            )
        mesh = fsdp_param.mesh_info
        chunks = self._chunk(
            gradient,
            mesh.shard_mesh_size,
            dim=fsdp_param.fsdp_placement.dim,
        )
        if self._dp_size > 1:
            # Each rank's gradient is a full parameter gradient. Only the
            # rows owned by this FSDP shard are retained, but every rank
            # reduces the same row region so the mean covers identical
            # parameter coordinates.
            shard = self._averaged_shard(chunks, mesh)
        else:
            shard = chunks[mesh.shard_mesh_rank]
        if tuple(shard.shape) != tuple(fsdp_param.sharded_size):
            raise ValueError("ST direct gradient shard does not match FSDP metadata")
        return self._from_local(shard, fsdp_param._sharding_spec)

    def _averaged_shard(self, chunks, mesh):

        if mesh.shard_mesh_size != self._dp_size:
            raise ValueError("ST gradient pilot requires a pure DP FSDP shard mesh")
        owner = mesh.shard_mesh_rank
        result = None
        for rank, shard in enumerate(chunks):
            # The full gradient can be a 1 GiB bfloat16 tensor while the
            # actor update has little free device memory. Average one bounded
            # accelerator chunk at a time and keep only this rank's shard on
            # CPU in float32.
            averaged = (
                torch.empty(shard.shape, dtype=torch.float32, device="cpu")
                if rank == owner
                else None
            )
            if shard.dim() == 0:
                piece = torch.empty((), dtype=torch.float32, device="cuda")
                piece.copy_(shard)
                dist.all_reduce(piece, op=dist.ReduceOp.AVG, group=self._dp_group)
                if averaged is not None:
                    averaged.copy_(piece)
            else:
                row_elements = max(1, shard[0].numel())
                rows = max(1, self.CHUNK_ELEMENTS // row_elements)
                for start in range(0, shard.shape[0], rows):
                    count = min(rows, shard.shape[0] - start)
                    piece = torch.empty(
                        (count, *shard.shape[1:]),
                        dtype=torch.float32,
                        device="cuda",
                    )
                    piece.copy_(shard.narrow(0, start, count))
                    dist.all_reduce(piece, op=dist.ReduceOp.AVG, group=self._dp_group)
                    if averaged is not None:
                        averaged.narrow(0, start, count).copy_(piece)
            if averaged is not None:
                result = averaged
        if result is None:
            raise ValueError("ST direct gradient shard rank is outside the FSDP mesh")
        return result


class SegmentEngine:
    @staticmethod
    def _segment_gradient_terms(
        meta_info: dict, enabled: bool
    ) -> tuple[dict, dict] | None:
        """Remove private autograd terms before standard Metric aggregation."""
        metrics = meta_info["metrics"]
        terms = metrics.pop("segment_gradient_terms", None)
        inputs = metrics.pop("segment_gradient_inputs", {})
        if not enabled:
            return None
        if not isinstance(terms, dict) or set(terms) != {"solve", "scoring"}:
            raise ValueError(
                "ST gradient pilot requires both retained segment loss terms"
            )
        return terms, inputs

    @staticmethod
    def _observe_segment_gradients(self, observer, terms, inputs) -> None:
        """Observe both live segment terms before the shared joint backward."""
        gradient_shards = []
        seen = set()
        for module in self.module.modules():
            state = getattr(module, "_get_fsdp_state", lambda: None)()
            group = getattr(state, "_fsdp_param_group", None)
            if group is None:
                continue
            for fsdp_param in group.fsdp_params:
                parameter = fsdp_param.sharded_param
                if id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                gradient_shards.append(
                    FSDPDirectGradientShard(
                        fsdp_param,
                        self.get_data_parallel_group(),
                        self.get_data_parallel_size(),
                    )
                )
        observer.observe(
            self.module.parameters(),
            solve_loss=terms["solve"],
            scoring_loss=terms["scoring"],
            input_metrics=inputs,
            gradient_shards=gradient_shards,
        )

    @staticmethod
    def _record_segment_gradients(self, data, observer) -> None:
        """Record accumulated direct evidence before clipping and optimizer_step."""

        global_step = int(
            tu.get_non_tensor_data(data=data, key="global_steps", default=0)
        )
        if not SegmentGradientPilot().enabled(os.environ, global_step):
            raise ValueError(
                "ST segment gradients were retained outside the explicit pilot"
            )
        observer.record(
            self.module.parameters(),
            dp_size=self.get_data_parallel_size(),
            rank=self.get_data_parallel_rank(),
            partition_id="train",
            global_step=global_step,
        )

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only=False
    ) -> list[TensorDict]:
        # note that the global_batch_size should include data on all the dp
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        return_model_output = tu.get_non_tensor_data(
            data=data, key="return_model_output", default=False
        )

        # compute num_tokens in global batch for loss normalization
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens,
            op=torch.distributed.ReduceOp.SUM,
            group=self.get_data_parallel_group(),
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())
        SegmentMiniBatchNormalizer().prepare(data, self.get_data_parallel_group())

        micro_batches, indices = prepare_micro_batches(
            data=data,
            dp_group=self.get_data_parallel_group(),
            same_micro_num_in_dp=True,
        )

        gradient_pilot = (
            SEGMENT_LOSS_TRACE.activate(
                os.environ,
                int(tu.get_non_tensor_data(data=data, key="global_steps", default=0)),
            )
            if not forward_only
            else False
        )
        if forward_only:
            SEGMENT_LOSS_TRACE.enabled = False
        output_lst = []
        gradient_observer = None
        if gradient_pilot:
            gradient_observer = DirectSegmentGradientEvidence()

        ctx = torch.no_grad() if forward_only else nullcontext()

        # getattr fallback: some subclasses (e.g. VeOmniEngine) bypass FSDPEngine.__init__
        # and _build_fsdp_module, so self.scaler may not be set.
        scaler = getattr(self, "scaler", None)

        for micro_batch_idx, micro_batch in enumerate(micro_batches):
            sync_ctx = (
                nullcontext()
                if forward_only
                else self._gradient_sync_context(
                    is_last_micro_batch=micro_batch_idx == len(micro_batches) - 1
                )
            )
            with ctx, sync_ctx:
                loss, meta_info = self.forward_step(
                    micro_batch, loss_function=loss_function, forward_only=forward_only
                )

                terms = (
                    SegmentEngine._segment_gradient_terms(meta_info, gradient_pilot)
                    if not forward_only
                    else None
                )
                if not forward_only:
                    if terms is not None:
                        # Do not wait for the last synchronized backward: its
                        # FSDP reduce-scatter can leave parameter .grad empty.
                        # Observe in no-sync mode, then restore exactly the
                        # gradients from earlier micro-batches.
                        # Temporarily disable sync for the observation itself.
                        # The fixed last-microbatch context does not restore
                        # this flag: it yields without entering a no-sync
                        # context. Restore the flag explicitly before the
                        # ordinary joint backward, including on observation
                        # errors; there is no public getter for this state.
                        self.module.set_requires_gradient_sync(False)
                        try:
                            SegmentEngine._observe_segment_gradients(
                                self, gradient_observer, terms[0], terms[1]
                            )
                        finally:
                            gradient_observer.restore()
                            self.module.set_requires_gradient_sync(
                                micro_batch_idx == len(micro_batches) - 1
                            )
                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if not return_model_output:
                        # Standard training discards model_output (train_batch pops it); keeping it accumulates
                        # full-length nested tensors across the mini-batch (∝ ppo_mini_batch * rollout_n) → OOM.
                        # Specialized callers such as Tinker may opt in when their response requires these outputs.
                        meta_info.pop("model_output", None)

            output_lst.append(meta_info)

        if gradient_pilot:
            SegmentEngine._record_segment_gradients(self, data, gradient_observer)

        # postprocess and return
        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)
