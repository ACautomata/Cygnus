"""Behavior of the verl plugin and its launcher boundary."""

import asyncio
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Optional

import pytest

torch = pytest.importorskip("torch")
tensordict = pytest.importorskip("tensordict")

from cygnus.verl.integration import CygnusPlugin

ROOT = Path(__file__).resolve().parents[2]
ST_CONFIG = ROOT / "configs" / "verl" / "rubric-rlcr-st.yaml"


def test_st_arm_recipe_enables_the_segment_loss_mode():
    config = ST_CONFIG.read_text(encoding="utf-8")

    assert "actor_rollout_ref.actor.loss_agg_mode: token-mean" in config
    assert "algorithm.adv_estimator: grpo" in config


def test_plugin_registers_st_only_for_consistent_arm(monkeypatch):
    callbacks = {}
    monkeypatch.setattr(
        "cygnus.verl.integration.register_post_import_hook",
        lambda callback, name: callbacks.update({name: callback}),
    )
    plugin = CygnusPlugin()
    monkeypatch.delenv("CYGNUS_SCORING_ARM", raising=False)
    monkeypatch.delenv("CYGNUS_SEGMENT_LOSS_MODE", raising=False)
    plugin.install("0.9.0")
    assert "verl.workers.utils.losses" not in callbacks
    assert "verl.workers.config.optimizer" in callbacks
    monkeypatch.setenv("CYGNUS_SCORING_ARM", "rubric-rlcr-st")
    with pytest.raises(ValueError):
        plugin.install("0.9.0")
    monkeypatch.setenv("CYGNUS_SEGMENT_LOSS_MODE", "joint_token_mean")
    plugin.install("0.9.0")
    assert "verl.workers.utils.losses" in callbacks
    actor = type("Actor", (), {"validate": lambda self, n, rows, model: rows})
    callbacks["verl.workers.config.actor"](SimpleNamespace(ActorConfig=actor))
    assert actor().validate(8, 16) == 32
    with pytest.raises(RuntimeError):
        plugin.install("0.10.0")


def test_linear_warmup_decay_and_original_scheduler(monkeypatch):
    monkeypatch.delenv("CYGNUS_SCORING_ARM", raising=False)
    monkeypatch.delenv("CYGNUS_SEGMENT_LOSS_MODE", raising=False)
    engine = type("Engine", (), {"_build_lr_scheduler": lambda self, opt: "stock"})
    CygnusPlugin().engine(SimpleNamespace(FSDPEngine=engine))
    instance = engine()
    config = SimpleNamespace(
        lr_scheduler_type="linear",
        total_training_steps=4,
        lr_warmup_steps=2,
        zero_indexed_step=True,
    )
    instance.optimizer_config = config
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1)
    schedule = instance._build_lr_scheduler(opt)
    rates = [schedule.get_last_lr()[0]]
    for _ in range(4):
        opt.step()
        schedule.step()
        rates.append(schedule.get_last_lr()[0])
    assert rates == [0, 0.5, 1, 0.5, 0]
    config.lr_scheduler_type = "cosine"
    assert instance._build_lr_scheduler(opt) == "stock"


@pytest.mark.parametrize("reason,mask", [("length", [0, 0]), ("stop", [1, 1])])
def test_finish_reason_survives_server_and_single_turn(reason, mask):
    async def generate(self):
        fields = {}
        server.extract_prompt_logprobs(
            SimpleNamespace(outputs=[SimpleNamespace(finish_reason=reason)]), 0, fields
        )
        return SimpleNamespace(stop_reason="completed", extra_fields=fields)

    async def run(self):
        result = await server.vLLMHttpServer().generate()
        assert result.stop_reason == ("length" if reason == "length" else "completed")
        result.response_mask = [1, 1]
        return result

    server = SimpleNamespace(
        vLLMHttpServer=type("Server", (), {"generate": generate}),
        extract_prompt_logprobs=lambda *args: None,
    )
    loop = SimpleNamespace(
        SingleTurnAgentLoop=type(
            "Loop", (), {"run": run, "enable_continuous_token": False}
        )
    )
    CygnusPlugin.server(server)
    CygnusPlugin.single_turn(loop)
    assert asyncio.run(loop.SingleTurnAgentLoop().run()).response_mask == mask


def test_distribution_uses_valid_tokens_only():
    module = SimpleNamespace(compute_is_metrics=lambda *args: {"original": 1})
    CygnusPlugin.correction(module)
    inputs = (torch.tensor([1.0, 99.0, 3.0]), None, None, torch.tensor([1, 0, 1]))
    assert module.compute_is_metrics(*inputs, "token")["rollout_is_quantile_p50"] == 2
    assert module.compute_is_metrics(*inputs, "sequence") == {"original": 1}


@dataclass
class SegmentPolicyTestConfig:
    """Minimal ActorConfig surface for SegmentPolicy.ppo_loss."""

    global_batch_info: dict = field(default_factory=dict)
    loss_scale_factor: float = 4.0
    loss_agg_mode: str = "token-mean"
    policy_loss: dict = field(default_factory=lambda: {"loss_mode": "vanilla"})
    entropy_coeff: float = 0.01
    use_kl_loss: bool = True
    kl_loss_type: str = "k1"
    kl_loss_coef: float = 0.1
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0

    def get(self, key, default=None):
        return getattr(self, key, default)


class SegmentPolicyLossHarness:
    """Load SegmentPolicy against the pinned verl agg_loss and policy loss."""

    SOURCE = ROOT / "tests" / "fixtures" / "verl" / "core_algos_policy_loss.py.txt"

    def load(self, monkeypatch):
        torch_mod = torch
        verl_f = SimpleNamespace(
            masked_sum=lambda values, mask: (values * mask).sum(),
            masked_mean=lambda values, mask: (values * mask).sum()
            / mask.sum().clamp_min(1),
        )
        algo_config_cls = type("AlgoConfig", (), {})
        namespace = {
            "torch": torch_mod,
            "Optional": object,
            "Any": object,
            "ActorConfig": object,
            "AlgoConfig": algo_config_cls,
            "verl_F": verl_f,
            "register_policy_loss": lambda _: lambda fn: fn,
        }
        namespace["Optional"] = Optional
        namespace["Any"] = Any
        exec(compile(self.SOURCE.read_text(), str(self.SOURCE), "exec"), namespace)
        agg_calls = []
        real_agg_loss = namespace["agg_loss"]

        def recording_agg_loss(*args, **kwargs):
            agg_calls.append(dict(kwargs))
            return real_agg_loss(*args, **kwargs)

        def kl_penalty_stub(logprob, ref_logprob, kl_penalty):
            return ref_logprob - logprob

        stubs = {
            "verl": ModuleType("verl"),
            "verl.trainer": ModuleType("verl.trainer"),
            "verl.trainer.ppo": ModuleType("verl.trainer.ppo"),
            "verl.trainer.ppo.core_algos": ModuleType("verl.trainer.ppo.core_algos"),
            "verl.utils": ModuleType("verl.utils"),
            "verl.utils.metric": ModuleType("verl.utils.metric"),
            "verl.workers": ModuleType("verl.workers"),
            "verl.workers.config": ModuleType("verl.workers.config"),
            "verl.workers.utils": ModuleType("verl.workers.utils"),
            "verl.workers.utils.padding": ModuleType("verl.workers.utils.padding"),
        }
        stubs["verl.trainer.ppo.core_algos"].agg_loss = recording_agg_loss
        stubs["verl.trainer.ppo.core_algos"].get_policy_loss_fn = (
            lambda mode: namespace["compute_policy_loss_vanilla"]
        )
        stubs["verl.trainer.ppo.core_algos"].kl_penalty = kl_penalty_stub
        stubs["verl.utils.metric"].AggregationType = SimpleNamespace(SUM="sum", MEAN="mean")
        stubs["verl.utils.metric"].Metric = SimpleNamespace
        stubs["verl.workers.config"].ActorConfig = SegmentPolicyTestConfig
        stubs["verl.workers.utils.padding"].no_padding_2_padding = lambda x, data: x
        for name, module in stubs.items():
            monkeypatch.setitem(sys.modules, name, module)

        spec = importlib.util.spec_from_file_location(
            "cygnus_verl_loss_under_test", ROOT / "cygnus" / "verl" / "loss.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.SegmentPolicy(), agg_calls

    def batch(self):
        NonTensorData, NonTensorStack, TensorDict = (
            tensordict.NonTensorData, tensordict.NonTensorStack, tensordict.TensorDict
        )
        return TensorDict(
            {
                "segment_type": NonTensorStack("solve", "scoring", "solve", "scoring"),
                "dp_size": NonTensorData(1),
                "batch_num_tokens": NonTensorData(8),
                "segment_batch_num_tokens": NonTensorData((4, 4)),
                "global_batch_size": NonTensorData(4),
                "response_mask": torch.ones(4, 3, dtype=torch.int64),
                "old_log_probs": torch.full((4, 3), -0.5),
                "advantages": torch.ones(4, 3),
                "ref_log_prob": torch.full((4, 3), -0.7),
            },
            batch_size=[4],
        )

    def model_output(self):
        return {
            "log_probs": torch.full((4, 3), -0.4, requires_grad=True),
            "entropy": torch.full((4, 3), 0.25, requires_grad=True),
        }


def test_segment_policy_ppo_loss_supports_entropy_and_kl_with_segment_counts(monkeypatch):
    policy, agg_calls = SegmentPolicyLossHarness().load(monkeypatch)
    loss, metrics = policy.ppo_loss(
        SegmentPolicyTestConfig(), SegmentPolicyLossHarness().model_output(),
        SegmentPolicyLossHarness().batch(),
    )

    assert torch.isfinite(loss)
    assert "actor/entropy_loss" in metrics
    assert "kl_loss" in metrics
    # Every pinned agg_loss call must receive only agg_loss-supported kwargs.
    assert len(agg_calls) == 2
    for call in agg_calls:
        assert "segment_batch_num_tokens" not in call
        assert set(call) == {
            "loss_mat", "loss_mask", "loss_agg_mode",
            "dp_size", "batch_num_tokens", "global_batch_size", "loss_scale_factor",
        }
