"""Strict HotPotQA recipe contract and its mutual exclusion with Math."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cygnus.adapters.verl_config import (
    GrpoRecipe,
    HotpotQaFullRecipe,
    HotpotQaSmokeRecipe,
    PaperMathRecipe,
)
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HOTPOTQA_RECIPE = ROOT / "configs" / "verl" / "hotpotqa-async.yaml"
MATH_RECIPE = ROOT / "configs" / "verl" / "rubric-rlcr.yaml"


class HotpotQaRecipeFixture:
    def __init__(self) -> None:
        self.values = dict(GrpoRecipe.load(HOTPOTQA_RECIPE).values)

    def recipe(self, **changes) -> GrpoRecipe:
        values = dict(self.values)
        values.update(changes)
        return GrpoRecipe(values)

    def copy_file(self, tmp_path: Path, **changes) -> Path:
        values = dict(self.values)
        values.update(changes)
        path = tmp_path / "hotpotqa-copy.yaml"
        path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
        return path

    def render(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "train", "recipe", *args],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )


class TestHotpotqaRecipe(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_full_hotpotqa_recipe_is_the_fixed_async_contract(self):
        fixture = HotpotQaRecipeFixture()

        HotpotQaFullRecipe(fixture.recipe()).validate()

        values = fixture.values
        assert values["trainer.total_epochs"] == 1
        assert values["trainer.total_training_steps"] == 312
        assert values["data.train_batch_size"] == 64
        assert values["data.max_prompt_length"] == 3072
        assert values["data.max_response_length"] == 1536
        assert values["data.filter_overlong_prompts"] is False
        assert values["data.truncation"] == "left"
        assert values["actor_rollout_ref.rollout.n"] == 32
        assert values["actor_rollout_ref.rollout.temperature"] == 0.7
        assert values["actor_rollout_ref.rollout.seed"] == 43
        assert values["actor_rollout_ref.rollout.calculate_log_probs"] is True
        assert values["actor_rollout_ref.rollout.max_model_len"] >= 7168
        assert values["actor_rollout_ref.actor.optim.lr"] == 1e-6
        assert values["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "constant"
        assert values["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"] == 0.05
        assert values["algorithm.adv_estimator"] == "grpo"
        assert values["algorithm.norm_adv_by_std_in_grpo"] is False
        assert values["algorithm.use_kl_in_reward"] is False
        assert values["algorithm.kl_ctrl.kl_coef"] == 0.0
        assert values["actor_rollout_ref.actor.use_kl_loss"] is False
        assert values["actor_rollout_ref.actor.kl_loss_coef"] == 0.0
        assert values["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
        assert values["actor_rollout_ref.actor.clip_ratio"] == 0.2
        assert values["actor_rollout_ref.actor.ppo_epochs"] == 1
        assert values["trainer.v1.trainer_mode"] == "colocate_async"
        assert values["trainer.v1.colocate_async.num_warmup_batches"] == 1
        assert values["trainer.v1.sampler.max_off_policy_threshold"] == 8
        assert values["algorithm.rollout_correction.rollout_is"] == "token"
        assert values["algorithm.rollout_correction.rollout_is_threshold"] == 2.0
        assert values["algorithm.rollout_correction.rollout_is_batch_normalize"] is False
        assert values["+actor_rollout_ref.rollout.enable_sleep_mode"] is False

    def test_full_hotpotqa_contract_rejects_a_changed_value(self):
        for key, value in [
            ("trainer.total_training_steps", 311),
            ("data.train_batch_size", 32),
            ("data.max_prompt_length", 2048),
            ("data.max_response_length", 1024),
            ("data.filter_overlong_prompts", True),
            ("data.truncation", "error"),
            ("actor_rollout_ref.rollout.n", 16),
            ("actor_rollout_ref.rollout.temperature", 0.8),
            ("actor_rollout_ref.rollout.calculate_log_probs", False),
            ("actor_rollout_ref.rollout.max_model_len", 7167),
            ("actor_rollout_ref.actor.optim.lr", 5e-6),
            ("actor_rollout_ref.actor.optim.lr_scheduler_type", "linear"),
            ("actor_rollout_ref.actor.optim.lr_warmup_steps_ratio", 0.2),
            ("algorithm.adv_estimator", "gae"),
            ("algorithm.norm_adv_by_std_in_grpo", True),
            ("algorithm.use_kl_in_reward", True),
            ("algorithm.kl_ctrl.kl_coef", 0.01),
            ("actor_rollout_ref.actor.use_kl_loss", True),
            ("actor_rollout_ref.actor.loss_agg_mode", "token-sum"),
            ("actor_rollout_ref.actor.clip_ratio", 0.28),
            ("actor_rollout_ref.actor.ppo_epochs", 2),
            ("trainer.v1.trainer_mode", "sync"),
            ("trainer.v1.colocate_async.num_warmup_batches", 0),
            ("trainer.v1.sampler.max_off_policy_threshold", 16),
            ("algorithm.rollout_correction.rollout_is", "sequence"),
            ("algorithm.rollout_correction.rollout_is_threshold", 1.0),
            ("algorithm.rollout_correction.rollout_is_batch_normalize", True),
            ("+actor_rollout_ref.rollout.enable_sleep_mode", True),
            ]:
            with self.subTest(key=key, value=value):
                fixture = HotpotQaRecipeFixture()

                with pytest.raises(ValueError) as caught:
                    HotpotQaFullRecipe(fixture.recipe(**{key: value})).validate()

                assert key in str(caught.value)

    def test_full_hotpotqa_contract_rejects_wrong_scalar_types(self):
        for key, value in [
            ("trainer.total_training_steps", 312.0),
            ("actor_rollout_ref.rollout.temperature", 1),
            ("actor_rollout_ref.actor.optim.lr", 1),
            ("actor_rollout_ref.actor.use_kl_loss", 0),
            ("data.filter_overlong_prompts", 0),
            ("algorithm.rollout_correction.rollout_is_batch_normalize", 0),
            ("data.truncation", 1),
            ("actor_rollout_ref.rollout.max_model_len", True),
            ("actor_rollout_ref.rollout.max_model_len", 7168.0),
            ]:
            with self.subTest(key=key, value=value):
                fixture = HotpotQaRecipeFixture()

                with pytest.raises(ValueError) as caught:
                    HotpotQaFullRecipe(fixture.recipe(**{key: value})).validate()

                assert key in str(caught.value)

    def test_full_hotpotqa_contract_rejects_missing_and_undeclared_keys(self):
        fixture = HotpotQaRecipeFixture()

        with pytest.raises(ValueError, match="trainer.total_training_steps"):
            HotpotQaFullRecipe(
                GrpoRecipe(
                    {
                        k: v
                        for k, v in fixture.values.items()
                        if k != "trainer.total_training_steps"
                    }
                )
            ).validate()
        with pytest.raises(ValueError, match="undeclared"):
            HotpotQaFullRecipe(
                fixture.recipe(**{"actor_rollout_ref.actor.extra_switch": True})
            ).validate()

    def test_smoke_contract_only_scales_steps_and_prompts(self):
        fixture = HotpotQaRecipeFixture()
        smoke_values = dict(fixture.values)
        smoke_values["trainer.total_training_steps"] = 4
        smoke_values["data.train_batch_size"] = 2
        smoke_values["actor_rollout_ref.actor.ppo_mini_batch_size"] = 2

        HotpotQaSmokeRecipe(GrpoRecipe(smoke_values)).validate()

        with pytest.raises(ValueError):
            HotpotQaSmokeRecipe(fixture.recipe()).validate()
        with pytest.raises(ValueError):
            HotpotQaSmokeRecipe(
                GrpoRecipe(
                    {
                        **smoke_values,
                        "actor_rollout_ref.actor.optim.lr": 5e-6,
                    }
                )
            ).validate()
        with pytest.raises(ValueError):
            HotpotQaSmokeRecipe(
                GrpoRecipe(
                    {
                        **smoke_values,
                        "trainer.v1.trainer_mode": "sync",
                    }
                )
            ).validate()

    def test_math_and_hotpotqa_full_contracts_are_mutually_exclusive(self):
        math = GrpoRecipe.load(MATH_RECIPE)
        hotpot = GrpoRecipe.load(HOTPOTQA_RECIPE)

        with pytest.raises(ValueError) as caught_math:
            HotpotQaFullRecipe(math).validate()
        assert "HotPotQA" in str(caught_math.value)

        with pytest.raises(ValueError) as caught_hotpot:
            PaperMathRecipe(hotpot).validate()
        assert "Math" in str(caught_hotpot.value)

    def test_renderer_accepts_hotpotqa_full_contract_and_rejects_both_modes(self):
        accepted = HotpotQaRecipeFixture().render(
            str(HOTPOTQA_RECIPE), "--require-full-hotpotqa"
        )
        assert accepted.returncode == 0, accepted.stderr
        assert "data.max_prompt_length=3072" in accepted.stdout
        assert "trainer.v1.trainer_mode=colocate_async" in accepted.stdout

        wrong_mode = HotpotQaRecipeFixture().render(
            str(HOTPOTQA_RECIPE), "--require-full-math"
        )
        assert wrong_mode.returncode != 0

        both = HotpotQaRecipeFixture().render(
            str(HOTPOTQA_RECIPE),
            "--require-full-math",
            "--require-full-hotpotqa",
        )
        assert both.returncode == 2
        assert "mutually exclusive" in both.stderr

    def test_renderer_rejects_a_recipe_that_downgrades_the_hotpotqa_contract(self):
        tmp_path = self._tmp_path
        fixture = HotpotQaRecipeFixture()
        path = fixture.copy_file(tmp_path, **{"trainer.total_training_steps": 4})

        result = HotpotQaRecipeFixture().render(str(path), "--require-full-hotpotqa")

        assert result.returncode != 0
        assert "trainer.total_training_steps" in result.stderr
