"""Behavior of the verl plugin and its launcher boundary."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cygnus.verl.integration import CygnusPlugin
import unittest

ROOT = Path(__file__).resolve().parents[2]
ST_CONFIG = ROOT / "configs" / "verl" / "rubric-rlcr-st.yaml"


class TestVerlPlugin(unittest.TestCase):

    def _monkeypatch(self):
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        return monkeypatch

    def test_st_arm_recipe_enables_the_segment_loss_mode(self):
        config = ST_CONFIG.read_text(encoding="utf-8")

        assert "actor_rollout_ref.actor.loss_agg_mode: token-mean" in config
        assert "algorithm.adv_estimator: grpo" in config

    def test_plugin_registers_st_only_for_consistent_arm(self):
        monkeypatch = self._monkeypatch()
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

    def test_linear_warmup_decay_and_original_scheduler(self):
        monkeypatch = self._monkeypatch()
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

    def test_finish_reason_survives_server_and_single_turn(self):
        for reason, mask in [("length", [0, 0]), ("stop", [1, 1])]:
            with self.subTest(reason=reason, mask=mask):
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

    def test_distribution_uses_valid_tokens_only(self):
        module = SimpleNamespace(compute_is_metrics=lambda *args: {"original": 1})
        CygnusPlugin.correction(module)
        inputs = (torch.tensor([1.0, 99.0, 3.0]), None, None, torch.tensor([1, 0, 1]))
        assert module.compute_is_metrics(*inputs, "token")["rollout_is_quantile_p50"] == 2
        assert module.compute_is_metrics(*inputs, "sequence") == {"original": 1}
