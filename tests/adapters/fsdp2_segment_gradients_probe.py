"""Run the production ST observer on two real FSDP2 ranks.

This small DCU integration probe does not replace the #150 pilot. Supply the
fixed source checkout and its pinned verl tree explicitly::

    PYTHONPATH=/openbayes/home/cygnus/python-packages:"$REPO":"$VERL" \
        /usr/bin/python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
        "$REPO/tests/adapters/fsdp2_segment_gradients_probe.py"

The manual command writes telemetry under ``--output`` (default
``/tmp/cygnus-fsdp2-segment-probe``). The pytest regression in
``tests/adapters/test_fsdp2_segment_gradients.py`` launches this probe with a
temporary output directory and skips when fewer than two CUDA devices exist::

    uv run pytest tests/adapters/test_fsdp2_segment_gradients.py
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard

import cygnus.adapters.segment_actor as segment_actor
from cygnus.verl.engine import SegmentEngine as transformer


class FSDPDiagnosticEngine:
    """Expose only the verl engine mesh interface used by the probe."""

    def __init__(self, model):
        self.module = model

    @staticmethod
    def get_data_parallel_group():
        return dist.group.WORLD

    @staticmethod
    def get_data_parallel_size():
        return dist.get_world_size()

    @staticmethod
    def get_data_parallel_rank():
        return dist.get_rank()


class FSDPSegmentGradientProbe:
    """Compare direct segment evidence with the synchronized joint norm."""

    def __init__(self, segment_actor, transformer, output: Path):
        self.segment_actor = segment_actor
        self.transformer = transformer
        self.output = output

    def run(self) -> None:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
        os.environ["CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR"] = str(self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        model = self.model()
        x = (
            torch.arange(16, device="cuda", dtype=torch.bfloat16).reshape(2, 8)
            / 16
            + rank
        )
        output = model(x).float()
        solve = output[:, :4].square().mean()
        scoring = output[:, 4:].square().mean() * 2
        observer = self.segment_actor.DirectSegmentGradientEvidence()
        engine = FSDPDiagnosticEngine(model)
        model.set_requires_gradient_sync(False)
        self.transformer._observe_segment_gradients(
            engine, observer, {"solve": solve, "scoring": scoring}, {}
        )
        observer.restore()
        model.set_requires_gradient_sync(True)
        (solve + scoring).backward()
        evidence = observer.record(
            model.parameters(), dp_size=2, rank=rank,
            partition_id="train", global_step=1,
        )
        joint_local = sum(
            float(gradient.detach().pow(2).sum())
            for parameter in model.parameters()
            for gradient in [parameter.grad]
            if gradient is not None
        )
        joint_global = torch.tensor(joint_local, device="cuda")
        dist.all_reduce(joint_global)
        metrics = evidence["metrics"]
        joint = metrics["segment/joint/gradient_norm"]
        if abs(joint - joint_global.sqrt().item()) > 1e-3:
            raise ValueError("direct joint norm differs from synchronized joint norm")
        direct_sum = sum(
            metrics[f"segment/{segment}/gradient_norm"] ** 2
            for segment in ("solve", "scoring")
        )
        if abs(direct_sum**0.5 - joint) > 1e-3:
            raise ValueError("disjoint segment gradient squares do not sum to the joint")
        if any(metrics[f"segment/{segment}/gradient_norm"] <= 0 for segment in ("solve", "scoring")):
            raise ValueError("both direct segment gradients must be nonzero")
        observed = [
            None if parameter.grad is None
            else parameter.grad.to_local().detach().float().clone()
            for parameter in model.parameters()
        ]
        reference = self.reference_gradients(x)
        if any(
            (left is None) != (right is None)
            or (
                left is not None
                and not torch.allclose(left, right, atol=1e-4, rtol=1e-4)
            )
            for left, right in zip(observed, reference, strict=True)
        ):
            raise ValueError("direct observation changed the shared joint gradient")
        print("FSDP2_SEGMENT_PROBE " + json.dumps({"rank": rank, **evidence}), flush=True)
        dist.destroy_process_group()

    def reference_gradients(self, x):
        """Run the same joint backward on a fresh model without observation."""
        model = self.model()
        output = model(x).float()
        solve = output[:, :4].square().mean()
        scoring = output[:, 4:].square().mean() * 2
        (solve + scoring).backward()
        return [
            None if parameter.grad is None
            else parameter.grad.to_local().detach().float().clone()
            for parameter in model.parameters()
        ]

    @staticmethod
    def model():
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("dp",))
        model = torch.nn.Sequential(
            torch.nn.Linear(8, 8, bias=False, device="cuda")
        )
        with torch.no_grad():
            model[0].weight.copy_(
                torch.arange(64, device="cuda").reshape(8, 8) / 64
            )
        kwargs = dict(
            mesh=mesh,
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                cast_forward_inputs=True,
            ),
            offload_policy=CPUOffloadPolicy(pin_memory=True),
            reshard_after_forward=True,
        )
        fully_shard(model[0], **kwargs)
        fully_shard(model, **kwargs)
        return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/cygnus-fsdp2-segment-probe")
    )
    args = parser.parse_args()
    FSDPSegmentGradientProbe(segment_actor, transformer, args.output).run()


if __name__ == "__main__":
    main()
