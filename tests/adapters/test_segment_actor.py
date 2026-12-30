"""Real-torch numerical contracts of the ST actor normalization adapter."""

import collections
import dataclasses
import enum
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")
NonTensorStack = tensordict.NonTensorStack
TensorDict = tensordict.TensorDict

from cygnus.adapters.segment_actor import (
    DirectSegmentGradientEvidence,
    JointSegmentActorLoss,
    SegmentGradientPilot,
    SegmentLossTrace,
    SegmentMiniBatchNormalizer,
)
import unittest
import tempfile

PRODUCTION_PATH = "cygnus/adapters/segment_actor.py"

class VanillaPpoSurrogate:
    """The vanilla PPO token surrogate, independent of the adapter."""

    def __call__(
        self,
        *,
        old_log_prob,
        log_prob,
        advantages,
        response_mask,
        loss_agg_mode,
        config,
        rollout_is_weights,
    ):
        assert loss_agg_mode == "token-sum"
        dp_size = config.global_batch_info["dp_size"]
        ratio = torch.exp(log_prob - old_log_prob)
        clipped = torch.clamp(
            ratio,
            1.0 - config.clip_ratio,
            1.0 + config.clip_ratio,
        )
        token_loss = -torch.minimum(
            ratio * advantages,
            clipped * advantages,
        )
        return (token_loss * response_mask).sum() * dp_size, {}


@dataclass
class ActorConfig:
    """Only the actor fields consumed by the numerical contract."""

    global_batch_info: dict = field(default_factory=dict)
    clip_ratio: float = 0.2
    clip_ratio_low: Optional[float] = None
    clip_ratio_high: Optional[float] = None

    def get(self, key, default=None):
        if key == "clip_ratio_c":
            return 3.0
        raise AssertionError(f"unexpected actor config lookup: {key}")


class ActorConfigFactory:
    """Supply the same standard and private denominator entries for both configs."""

    def create(self, config_type, counts, dp_size=1):
        return config_type(
            global_batch_info={
                "segment_batch_num_tokens": counts,
                "dp_size": dp_size,
                "batch_num_tokens": sum(counts),
                "global_batch_size": 2,
                "loss_scale_factor": 4,
            }
        )


class ReduceOperation:
    SUM = "sum"


class DistributedProbe:
    """Gloo DP and metric doubles; they do not replace the loss arithmetic."""

    def __init__(self, remote_counts=(0, 0)):
        self.reduce_calls = 0
        self.remote_counts = remote_counts

    def all_reduce(self, tensor, op=None, group=None):
        self.reduce_calls += 1
        tensor.add_(torch.tensor(self.remote_counts, dtype=tensor.dtype))

    def is_initialized(self):
        return True

    ReduceOp = ReduceOperation


class AggregationType:
    MEAN = "mean"
    SUM = "sum"


class Metric:
    def __init__(self, value, aggregation):
        self.value = value
        self.aggregation = aggregation


class MetricProbe:
    """Record the same values that verl's Metric wrapper would retain."""
    AggregationType = AggregationType
    Metric = Metric


class UnsupportedAlgoConfig:
    pass


class MaskedArithmetic:
    def masked_sum(self, values, mask):
        return (values * mask).sum()

    def masked_mean(self, values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)


class PinnedVerlMetrics:
    """Execute the pinned DP aggregator, not a permissive local stand-in."""

    SOURCE = Path(__file__).resolve().parents[1] / (
        "fixtures/verl/metric_utils.py.txt"
    )

    def __init__(self):
        namespace = {
            "enum": enum,
            "Any": Any,
            "Optional": Optional,
            "Union": Union,
            "np": pytest.importorskip("numpy"),
            "torch": torch,
        }
        exec(
            compile(self.SOURCE.read_text(), str(self.SOURCE), "exec"),
            namespace,
        )
        self.metric = namespace["Metric"]

    def aggregate(self, rank_outputs):
        """Mirror append_to_dict, DP allgather, then Metric.aggregate_dp."""
        rank_metrics = []
        for rank in rank_outputs:
            metrics = {}
            for output in rank:
                for key, value in output.items():
                    assert isinstance(value, MetricProbe.Metric)
                    metric = self.metric(
                        value=value.value,
                        aggregation=value.aggregation,
                    )
                    if key not in metrics:
                        metrics[key] = metric.init_list()
                    metrics[key].extend(metric)
            rank_metrics.append(metrics)
        gathered = {}
        for metrics in rank_metrics:
            for key, value in metrics.items():
                gathered.setdefault(key, []).append(value)
        return {
            key: self.metric.aggregate_dp(values)
            for key, values in gathered.items()
        }










































class PinnedVerlBaseConfig:
    """Load the exact pinned verl BaseConfig, including FrozenInstanceError."""

    SOURCE = Path(__file__).resolve().parents[1] / (
        "fixtures/verl/base_config.py.txt"
    )

    def load(self):
        namespace = {
            "collections": collections,
            "FrozenInstanceError": dataclasses.FrozenInstanceError,
            "dataclass": dataclass,
            "fields": dataclasses.fields,
            "Any": Any,
        }
        exec(compile(self.SOURCE.read_text(), str(self.SOURCE), "exec"), namespace)
        return namespace["BaseConfig"]


FrozenActorConfig = dataclass(
    type(
        "FrozenActorConfig",
        (PinnedVerlBaseConfig().load(),),
        {
            "__annotations__": {
                "global_batch_info": dict,
                "clip_ratio": float,
                "clip_ratio_low": Optional[float],
                "clip_ratio_high": Optional[float],
            },
            "global_batch_info": field(default_factory=dict),
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
        },
    )
)


class PinnedVerlPolicyLoss:
    """Execute the pinned verl policy loss and its real agg_loss signature."""

    SOURCE = Path(__file__).resolve().parents[1] / (
        "fixtures/verl/core_algos_policy_loss.py.txt"
    )

    def __init__(self):
        namespace = {
            "torch": torch,
            "Optional": Optional,
            "Any": Any,
            "ActorConfig": ActorConfig,
            "AlgoConfig": UnsupportedAlgoConfig,
            "verl_F": MaskedArithmetic(),
            "register_policy_loss": lambda _: lambda function: function,
        }
        exec(
            compile(self.SOURCE.read_text(), str(self.SOURCE), "exec"),
            namespace,
        )
        self.function = namespace["compute_policy_loss_vanilla"]


class LeafGradientCapture:
    """Mimic the patched FSDP capture with a real post-accumulate hook."""

    def __init__(self, parameter):
        self.parameter = parameter
        self.handle = None
        self.captured = None

    def begin(self):
        self.captured = None
        self.handle = self.parameter.register_post_accumulate_grad_hook(
            self.capture
        )

    def capture(self, parameter):
        gradient = parameter.grad
        if gradient is None:
            return
        parameter.grad = None
        self.captured = gradient.detach().clone()

    def process(self):
        captured = self.captured
        self.captured = None
        return captured

    def end(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.captured = None


class DirectSegmentGradientEvidenceFixture:
    """Drive the observer through the same backward order as the FSDP patch."""

    def measure(
        self,
        parameter,
        solve_loss,
        scoring_loss,
        telemetry_dir,
    ):
        with patch.dict(
            os.environ,
            {
                "CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean",
                "CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(telemetry_dir),
            },
        ):
            observer = DirectSegmentGradientEvidence()
            observer.observe(
                [parameter], solve_loss=solve_loss, scoring_loss=scoring_loss
            )
            observer.restore()
            (solve_loss + scoring_loss).backward()
            return observer.record(
                [parameter], dp_size=1, rank=0,
                partition_id="train", global_step=3,
            )


class SegmentMicroBatch:
    """Padded per-token surrogate values for a variable-size micro-batch."""

    def __init__(self, solve_surrogates, scoring_surrogates):
        self.solve_surrogates = solve_surrogates
        self.scoring_surrogates = scoring_surrogates
        self.solve_mask = [
            [int(value != 0.0) for value in row] for row in solve_surrogates
        ]
        self.scoring_mask = [
            [int(value != 0.0) for value in row] for row in scoring_surrogates
        ]


class SegmentActorFixture:
    """Drive the production loss with real torch and real PPO arithmetic."""

    def accumulate(self, batches, config):
        total = torch.tensor(0.0)
        for batch in batches:
            loss, _ = self.compute(batch, config)
            total = total + loss
        return total.item()

    def compute(
        self,
        batch,
        config,
        trace=None,
        policy_loss_fn=None,
        log_prob_shift=0.0,
    ):
        rows = []
        for values, mask, segment_type in (
            (batch.solve_surrogates, batch.solve_mask, "solve"),
            (batch.scoring_surrogates, batch.scoring_mask, "scoring"),
        ):
            for row, row_mask in zip(values, mask):
                if any(row_mask):
                    rows.append((row, row_mask, segment_type))
        surrogates = torch.tensor([row for row, _, _ in rows])
        log_probs = surrogates + log_prob_shift
        # Ratios default to one: current = old = -advantage. The adapter only
        # chooses row masks and denominators; this fixture supplies the
        # independent PPO surrogate arithmetic.
        old_log_probs = surrogates.clone()
        advantages = surrogates.clone()
        response_mask = torch.tensor([mask for _, mask, _ in rows])
        segment_types = [segment for _, _, segment in rows]
        return JointSegmentActorLoss(
            metric_module=MetricProbe, trace=trace
        ).compute(
                policy_loss_fn=policy_loss_fn or VanillaPpoSurrogate(),
                old_log_prob=old_log_probs,
                log_prob=log_probs,
                advantages=advantages,
                response_mask=response_mask,
                segment_types=segment_types,
                config=config,
                rollout_is_weights=None,
                dp_group=None,
            metric_aggregation="sum",
        )


class TestSegmentActor(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_empty_segment_microbatches_keep_verl_dp_metric_lengths_aligned(self):
        """Reproduce unequal DP Metric.values counts for segment-empty microbatches."""
        config = ActorConfigFactory().create(ActorConfig, (2, 1))
        solve = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[],
        )
        scoring = SegmentMicroBatch(
            solve_surrogates=[],
            scoring_surrogates=[[5.0, 5.0, 0.0, 0.0]],
        )
        fixture = SegmentActorFixture()
        policy_loss = PinnedVerlPolicyLoss().function
        rank_outputs = [
            [
                fixture.compute(
                    batch,
                    config,
                    policy_loss_fn=policy_loss,
                    log_prob_shift=0.25,
                )[1]
                for batch in rank
            ]
            for rank in ((solve, scoring), (solve, solve))
        ]

        reduced = PinnedVerlMetrics().aggregate(rank_outputs)

        expected = {
            "solve": {"ppo_kl": -0.1875, "pg_clipfrac": 0.75},
            "scoring": {"ppo_kl": -0.0625, "pg_clipfrac": 0.25},
        }
        for segment, metrics in expected.items():
            for name, value in metrics.items():
                assert reduced[f"segment/{segment}/{name}"] == pytest.approx(value)
            assert reduced[f"segment/{segment}/pg_clipfrac_lower"] == pytest.approx(0.0)

    def test_unequal_micro_batches_accumulate_one_global_token_mean(self):
        config = ActorConfigFactory().create(ActorConfig, (8, 3))
        # dp_size=1 here; FSDP's token-sum scaling is exercised by the PPO fake.
        # ratio=1 and positive advantages, so the worked example is a sum of
        # negative advantages. solve: (2+2+2) + (4+4+4) over 8 tokens;
        # scoring: (2+2) + 5 over 3 tokens.
        first = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 2.0, 0.0]],
            scoring_surrogates=[[2.0, 2.0, 0.0, 0.0]],
        )
        second = SegmentMicroBatch(
            solve_surrogates=[[4.0, 4.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 0.0, 0.0, 0.0]],
        )

        total = SegmentActorFixture().accumulate([first, second], config)

        assert total == pytest.approx(-(18.0 / 8.0 + 9.0 / 3.0))
        one = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 2.0, 0.0], [4.0, 4.0, 4.0, 0.0]],
            scoring_surrogates=[[2.0, 2.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]],
        )
        assert SegmentActorFixture().accumulate([one], config) == pytest.approx(total)

    def test_invalid_scoring_rows_add_no_tokens_or_gradient(self):
        config = ActorConfigFactory().create(ActorConfig, (2, 0))
        batch = SegmentMicroBatch(
            solve_surrogates=[[3.0, 3.0, 0.0, 0.0]],
            scoring_surrogates=[[99.0, 99.0, 0.0, 0.0]],
        )
        batch.scoring_mask = [[0, 0, 0, 0]]

        assert SegmentActorFixture().accumulate([batch], config) == pytest.approx(-3.0)

    def test_minibatch_preparation_counts_segment_masks_before_microbatch_split(self):
        data = TensorDict(
            {
                "loss_mask": torch.tensor(
                    [[1, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
                ),
                "segment_type": NonTensorStack("solve", "scoring", "scoring"),
            },
            batch_size=[3],
        )
        distributed = DistributedProbe()
        with (
            patch.dict(os.environ, {"CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean"}),
            patch("torch.distributed", distributed),
        ):
            SegmentMiniBatchNormalizer().prepare(data, dp_group="dp")

        assert data["segment_batch_num_tokens"] == (3, 2)
        assert data.get("segment_batch_num_tokens").data == (3, 2)
        assert distributed.reduce_calls == 1

    def test_nontensor_denominators_survive_preparation_and_dp_averaging(self):
        data = TensorDict(
            {
                "loss_mask": torch.tensor(
                    [[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
                ),
                "segment_type": NonTensorStack("solve", "scoring", "scoring"),
            },
            batch_size=[3],
        )
        distributed = DistributedProbe(remote_counts=(6, 2))
        with (
            patch.dict(os.environ, {"CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean"}),
            patch("torch.distributed", distributed),
        ):
            SegmentMiniBatchNormalizer().prepare(data, dp_group="dp")

        counts = data["segment_batch_num_tokens"]
        assert counts == (8, 3)
        assert data.get("segment_batch_num_tokens").data == counts
        batch = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 0, 0, 0]],
        )
        config = ActorConfigFactory().create(ActorConfig, counts, dp_size=2)
        loss, metrics = SegmentActorFixture().compute(batch, config)

        # token-sum multiplies the local sum by dp_size. FSDP later averages
        # the two ranks, so the reduced gradient is the global token mean.
        assert loss.item() == pytest.approx(-(8.0 / 8.0 + 10.0 / 3.0))
        assert metrics["segment/solve/effective_tokens"].value == 8
        assert metrics["segment/scoring/effective_tokens"].value == 3

    def test_joint_loss_retains_each_segment_term_only_for_gradient_observation(self):
        config = ActorConfigFactory().create(ActorConfig, (2, 2))
        batch = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 5.0, 0.0, 0.0]],
        )

        trace = SegmentLossTrace()
        trace.enabled = True
        loss, metrics = SegmentActorFixture().compute(batch, config, trace=trace)

        assert loss.item() == pytest.approx(-7.0)
        assert set(metrics["segment_gradient_terms"]) == {"solve", "scoring"}
        assert metrics["segment_gradient_terms"]["solve"].item() == pytest.approx(
            -2.0
        )
        assert metrics["segment_gradient_terms"]["scoring"].item() == pytest.approx(
            -5.0
        )

    def test_full_run_joint_loss_does_not_retain_autograd_terms(self):
        config = ActorConfigFactory().create(ActorConfig, (2, 2))
        batch = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 5.0, 0.0, 0.0]],
        )

        _, metrics = SegmentActorFixture().compute(batch, config)

        assert "segment_gradient_terms" not in metrics

    def test_disjoint_segment_gradient_squares(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
        solve = 3 * parameter[0]
        scoring = -4 * parameter[1]
        evidence = DirectSegmentGradientEvidenceFixture().measure(
            parameter, solve, scoring, self._tmp_path()
        )
        assert evidence["dp_size"] == 1
        assert parameter.grad.tolist() == [3.0, -4.0]
        metrics = evidence["metrics"]
        assert metrics["segment/solve/gradient_norm"] ** 2 == 9
        assert metrics["segment/scoring/gradient_norm"] ** 2 == 16
        assert metrics["segment/joint/gradient_norm"] ** 2 == 25

    def test_chunked_disjoint_segment_gradient_squares(self):
        # Two rows per chunk and a one-row tail. Moving 12 onto 9 adds
        # the cross term 2 * 9 * 12 without changing either segment norm.
        solve = torch.zeros(5, 2)
        solve[1, 1], solve[2, 0] = 9, -12
        for position, expected_joint in [((0, 0), 625), ((1, 1), 841)]:
            scoring = torch.zeros_like(solve)
            scoring[position], scoring[4, 1] = 12, -16
            parameter = torch.nn.Parameter(torch.ones_like(solve))
            with patch.object(DirectSegmentGradientEvidence, "CHUNK_ELEMENTS", 4):
                evidence = DirectSegmentGradientEvidenceFixture().measure(
                    parameter,
                    (parameter * solve).sum(),
                    (parameter * scoring).sum(),
                    self._tmp_path(),
                )
            metrics = evidence["metrics"]
            solve_square = metrics["segment/solve/gradient_norm"] ** 2
            scoring_square = metrics["segment/scoring/gradient_norm"] ** 2
            joint_square = metrics["segment/joint/gradient_norm"] ** 2
            assert (solve_square, scoring_square, joint_square) == (225, 400, expected_joint)
            if position == (0, 0):
                assert joint_square == solve_square + scoring_square
            else:
                assert joint_square != solve_square + scoring_square

    def test_direct_segment_gradient_norms_measure_real_shared_parameters(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        solve_loss = parameter.sum()
        scoring_loss = 2 * parameter[0] - parameter[1]
        evidence = DirectSegmentGradientEvidenceFixture().measure(
            parameter=parameter,
            solve_loss=solve_loss,
            scoring_loss=scoring_loss,
            telemetry_dir=tmp_path,
        )

        metrics = evidence["metrics"]
        assert metrics["segment/solve/gradient_norm"] == pytest.approx(2**0.5)
        assert metrics["segment/scoring/gradient_norm"] == pytest.approx(5**0.5)
        assert metrics["segment/joint/gradient_norm"] == pytest.approx(3.0)
        record = json.loads(
            (tmp_path / "segment_update_telemetry.jsonl").read_text().strip()
        )
        assert record["event"] == "segment_gradient"
        assert record["metrics"] == metrics
        assert record["scope"] == "pre_clip_full_parameter_microbatch_accumulated"
        assert parameter.grad.tolist() == [3.0, 0.0]

    def test_nonzero_dp_rank_also_persists_its_direct_gradient_evidence(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        observer = DirectSegmentGradientEvidence()
        with patch.dict(
            os.environ, {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)}
        ):
            observer.observe(
                [parameter],
                solve_loss=parameter.sum() * 0,
                scoring_loss=parameter.sum() * 5,
            )
            observer.restore()
            (parameter.sum() * 5).backward()
            evidence = observer.record(
                [parameter],
                dp_size=1,
                rank=3,
                partition_id="train",
                global_step=1,
            )

        records = [
            json.loads(line)
            for line in (tmp_path / "segment_update_telemetry.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(records) == 1
        assert records[0]["rank"] == 3
        assert records[0]["metrics"] == evidence["metrics"]
        assert records[0]["metrics"]["segment/solve/gradient_norm"] == 0.0
        assert records[0]["metrics"]["segment/scoring/gradient_norm"] == 5.0

    def test_segment_gradients_accumulate_in_gradient_space_across_micro_batches(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        observer = DirectSegmentGradientEvidence()
        with patch.dict(
            os.environ,
            {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)},
        ):
            for solve_scale, scoring_scale in ((1.0, 2.0), (3.0, 4.0)):
                solve_loss = parameter.sum() * solve_scale
                scoring_loss = parameter.sum() * scoring_scale
                observer.observe(
                    [parameter], solve_loss=solve_loss, scoring_loss=scoring_loss
                )
                observer.restore()
                (solve_loss + scoring_loss).backward()
            evidence = observer.record(
                [parameter], dp_size=1, rank=0,
                partition_id="train", global_step=1,
            )

        assert evidence["metrics"]["segment/solve/gradient_norm"] == pytest.approx(4.0)
        assert evidence["metrics"]["segment/scoring/gradient_norm"] == pytest.approx(6.0)
        assert evidence["metrics"]["segment/joint/gradient_norm"] == pytest.approx(10.0)
        assert evidence["loss_values"] == {"solve": [3.0, 9.0], "scoring": [6.0, 12.0]}

    def test_direct_backward_restores_gradients_without_touching_parameter_grad(self):
        tmp_path = self._tmp_path()
        """Observed backward gradients are restored and leave no parameter.grad."""
        sharded = torch.nn.Parameter(torch.tensor([0.0]))
        unsharded = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        observer = DirectSegmentGradientEvidence()
        with patch.dict(
            os.environ, {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)}
        ):
            observer.observe(
                [sharded],
                solve_loss=unsharded[0] * 2,
                scoring_loss=unsharded[1] * 5,
                gradient_parameters=[unsharded],
            )
            assert sharded.grad is None
            assert unsharded.grad is None
            evidence = observer.record(
                [sharded], dp_size=1, rank=0,
                partition_id="train", global_step=1,
            )

        assert evidence["metrics"]["segment/solve/gradient_norm"] == pytest.approx(2.0)
        assert evidence["metrics"]["segment/scoring/gradient_norm"] == pytest.approx(5.0)
        assert sharded.grad is None
        assert unsharded.grad is None

    def test_chunked_square_sum_matches_a_full_tensor_sum(self):
        tensor = torch.arange(1, 11, dtype=torch.float32).reshape(5, 2)
        with patch.object(DirectSegmentGradientEvidence, "CHUNK_ELEMENTS", 2):
            square = DirectSegmentGradientEvidence._square_sum(torch, tensor)
            empty = DirectSegmentGradientEvidence._square_sum(
                torch, tensor[:0]
            )

        assert square.item() == pytest.approx(385.0)
        assert empty.item() == 0.0

    def test_fsdp_observation_captures_leaf_gradient_and_clears_shared_grad(self):
        tmp_path = self._tmp_path()
        sharded = torch.nn.Parameter(torch.tensor([0.0]))
        unsharded = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        observer = DirectSegmentGradientEvidence()
        shard = LeafGradientCapture(unsharded)
        with patch.dict(
            os.environ, {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)}
        ):
            observer.observe(
                [sharded],
                solve_loss=unsharded[0] * 2,
                scoring_loss=unsharded[1] * 5,
                gradient_shards=[shard],
            )
            evidence = observer.record(
                [sharded], dp_size=1, rank=0,
                partition_id="train", global_step=1,
            )

        assert evidence["metrics"]["segment/solve/gradient_norm"] == pytest.approx(2.0)
        assert evidence["metrics"]["segment/scoring/gradient_norm"] == pytest.approx(5.0)
        assert unsharded.grad is None
        assert shard.handle is None

    def test_pre_backward_observation_avoids_the_released_joint_graph(self):
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        solve_loss = parameter.sum() * 2
        scoring_loss = parameter.sum() * 5
        (solve_loss + scoring_loss).backward()

        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            scoring_loss.backward()

        solve_loss = parameter.sum() * 2
        scoring_loss = parameter.sum() * 5
        observer = DirectSegmentGradientEvidence()
        observer.observe(
            [parameter], solve_loss=solve_loss, scoring_loss=scoring_loss
        )
        observer.restore()
        (solve_loss + scoring_loss).backward()
        evidence = observer.record(
            [parameter], dp_size=1, rank=0,
            partition_id="train", global_step=1,
        )
        assert evidence["metrics"]["segment/solve/gradient_norm"] == pytest.approx(2.0)
        assert evidence["metrics"]["segment/scoring/gradient_norm"] == pytest.approx(5.0)

    def test_observation_restores_prior_gradients_before_the_real_joint_backward(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        previous = torch.tensor([7.0, 11.0])
        parameter.grad = previous
        observer = DirectSegmentGradientEvidence()
        with patch.dict(
            os.environ, {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)}
        ):
            observer.observe(
                [parameter],
                solve_loss=parameter[0] * 2,
                scoring_loss=parameter[1] * 5,
            )
            assert parameter.grad is previous
            assert parameter.grad.tolist() == [7.0, 11.0]
            observer.restore()
            assert parameter.grad is previous
            parameter.grad += torch.tensor([2.0, 5.0])
            evidence = observer.record(
                [parameter], dp_size=1, rank=0,
                partition_id="train", global_step=1,
            )
        assert parameter.grad.tolist() == [9.0, 16.0]
        assert evidence["metrics"]["segment/solve/gradient_norm"] == pytest.approx(2.0)
        assert evidence["metrics"]["segment/scoring/gradient_norm"] == pytest.approx(5.0)
        assert evidence["metrics"]["segment/joint/gradient_norm"] == pytest.approx(337.0**0.5)

    def test_pilot_input_metrics_distinguish_ppo_clipping_from_zero_advantage(self):
        log_prob = torch.tensor([[0.5, -0.5, 0.0, 0.0]])
        inputs = JointSegmentActorLoss._input_metrics(
            advantages=torch.tensor([[2.0, 2.0, 0.0, 0.0]]),
            old_log_prob=torch.zeros_like(log_prob),
            log_prob=log_prob,
            masks={
                "solve": torch.zeros(1, 4, dtype=torch.bool),
                "scoring": torch.tensor([[True, True, False, False]]),
            },
            global_counts=(0, 2),
            clip_ratio_low=0.2,
            clip_ratio_high=0.2,
        )
        assert inputs["segment/scoring/nonzero_advantage_tokens"] == 2
        assert inputs["segment/scoring/clipped_tokens"] == 2
        assert inputs["segment/scoring/clipped_token_fraction"] == pytest.approx(1.0)
        assert inputs["segment/scoring/min_ratio"] == pytest.approx(torch.exp(torch.tensor(-0.5)).item())
        assert inputs["segment/scoring/max_ratio"] == pytest.approx(torch.exp(torch.tensor(0.5)).item())

    def test_gradient_pilot_is_explicit_and_limited_to_the_first_step(self):
        environment = {"CYGNUS_SEGMENT_LOSS_MODE": "joint_token_mean"}

        assert not SegmentGradientPilot().enabled(environment, 1)
        with patch.dict(environment, {"CYGNUS_ST_GRADIENT_PILOT": "1"}):
            assert SegmentGradientPilot().enabled(environment, 1)
            with pytest.raises(ValueError, match="step 1"):
                SegmentGradientPilot().enabled(environment, 2)

    def test_gradient_pilot_records_the_actor_inputs_and_retained_loss_scalars(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0]))
        batch = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 5.0, 0.0, 0.0]],
        )
        trace = SegmentLossTrace()
        trace.enabled = True

        loss, metrics = SegmentActorFixture().compute(
            batch,
            ActorConfigFactory().create(ActorConfig, (2, 2)),
            trace=trace,
        )

        assert loss.item() == pytest.approx(-7.0)
        assert metrics["segment_gradient_terms"]["solve"].item() == pytest.approx(-2.0)
        assert metrics["segment_gradient_terms"]["scoring"].item() == pytest.approx(-5.0)
        inputs = metrics["segment_gradient_inputs"]
        assert inputs["segment/solve/effective_tokens"] == 2
        assert inputs["segment/scoring/effective_tokens"] == 2
        assert inputs["segment/solve/nonzero_advantage_tokens"] == 2
        assert inputs["segment/scoring/nonzero_advantage_tokens"] == 2
        assert inputs["segment/scoring/advantage_sum"] == pytest.approx(10.0)
        assert inputs["segment/solve/old_logprob_finite"] is True
        assert inputs["segment/scoring/old_logprob_finite"] is True
        with patch.dict(os.environ, {"CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR": str(tmp_path)}):
            observer = DirectSegmentGradientEvidence()
            observer.observe(
                [parameter],
                solve_loss=parameter.sum() * 2,
                scoring_loss=parameter.sum() * 5,
                input_metrics=inputs,
            )
            observer.restore()
            (parameter.sum() * 7).backward()
            evidence = observer.record(
                [parameter], dp_size=1, rank=0,
                partition_id="train", global_step=1,
            )
        assert evidence["input_metrics"][0]["segment/scoring/effective_tokens"] == 2
        assert evidence["loss_values"]["scoring"] == [pytest.approx(15.0)]

    def test_zero_scoring_gradient_is_real_evidence_not_an_unavailable_metric(self):
        tmp_path = self._tmp_path()
        parameter = torch.nn.Parameter(torch.tensor([3.0]))

        evidence = DirectSegmentGradientEvidenceFixture().measure(
            parameter=parameter,
            solve_loss=parameter.sum(),
            scoring_loss=parameter.sum() * 0,
            telemetry_dir=tmp_path,
        )

        assert evidence["metrics"]["segment/scoring/gradient_norm"] == 0.0
        assert evidence["metrics"]["segment/scoring/gradient_norm_status"] == (
            "available"
        )

    def test_joint_loss_uses_pinned_verl_without_leaking_private_denominator(self):
        batch = SegmentMicroBatch(
            solve_surrogates=[[2.0, 2.0, 0.0, 0.0]],
            scoring_surrogates=[[5.0, 5.0, 0.0, 0.0]],
        )
        config = FrozenActorConfig(
            global_batch_info={
                "segment_batch_num_tokens": (2, 2),
                "dp_size": 1,
                "batch_num_tokens": 4,
                "global_batch_size": 2,
                "loss_scale_factor": 4,
            }
        )

        loss, _ = SegmentActorFixture().compute(
            batch, config, policy_loss_fn=PinnedVerlPolicyLoss().function
        )

        assert loss.item() == pytest.approx(-7.0)
        assert config.global_batch_info == {
            "segment_batch_num_tokens": (2, 2),
            "dp_size": 1,
            "batch_num_tokens": 4,
            "global_batch_size": 2,
            "loss_scale_factor": 4,
        }
