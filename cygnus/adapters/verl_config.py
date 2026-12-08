"""The GRPO paper recipe as Hydra overrides for verl 0.9."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml


class GrpoRecipe:
    """A validated flat mapping of verl config keys to paper values.

    ``configs/verl/grpo.yaml`` holds the paper recipe only. Run-time values
    (paths, batch-size reductions for smoke runs, total steps) are appended by
    the launcher and therefore override this recipe.
    """

    REQUIRED_KEYS = (
        "trainer.total_epochs",
        "trainer.total_training_steps",
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "data.filter_overlong_prompts",
        "data.truncation",
        "data.shuffle",
        "data.seed",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.temperature",
        "actor_rollout_ref.rollout.seed",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.actor.optim.lr_scheduler_type",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio",
        "actor_rollout_ref.actor.use_kl_loss",
        "actor_rollout_ref.actor.kl_loss_coef",
        "actor_rollout_ref.actor.entropy_coeff",
        "actor_rollout_ref.actor.loss_agg_mode",
        "actor_rollout_ref.actor.clip_ratio",
        "actor_rollout_ref.actor.ppo_mini_batch_size",
        "actor_rollout_ref.actor.ppo_epochs",
        "actor_rollout_ref.actor.data_loader_seed",
        "actor_rollout_ref.actor.fsdp_config.seed",
        "actor_rollout_ref.actor.strategy",
        "algorithm.adv_estimator",
        "algorithm.norm_adv_by_std_in_grpo",
        "algorithm.use_kl_in_reward",
        "algorithm.kl_ctrl.kl_coef",
        "+actor_rollout_ref.rollout.enable_sleep_mode",
    )

    def __init__(self, values: Mapping[str, Any]) -> None:
        self.values = dict(values)

    @classmethod
    def load(cls, path: Path) -> GrpoRecipe:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"{path}: recipe must be a YAML mapping")
        return cls(payload)

    def validate(self) -> None:
        missing = [
            key for key in self.REQUIRED_KEYS if key not in self.values
        ]
        if missing:
            raise ValueError(
                "recipe is missing required keys: " + ", ".join(missing)
            )
        for key, value in self.values.items():
            if not isinstance(value, (bool, int, float, str)):
                raise ValueError(
                    f"recipe value for {key!r} is not a scalar: {value!r}"
                )

    def overrides(self) -> list[str]:
        self.validate()
        return [
            f"{key}={self._render(value)}"
            for key, value in self.values.items()
        ]

    def _render(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)


class PaperMathRecipe:
    """The exact synchronous Math contract required by the main experiment."""

    EXPECTED = {
        "trainer.total_epochs": 0.5,
        "trainer.total_training_steps": 234,
        "data.train_batch_size": 64,
        "data.max_prompt_length": 1024,
        "data.max_response_length": 4096,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "data.shuffle": True,
        "data.seed": 43,
        "actor_rollout_ref.rollout.n": 32,
        "actor_rollout_ref.rollout.temperature": 0.7,
        "actor_rollout_ref.rollout.seed": 43,
        "actor_rollout_ref.actor.optim.lr": 5.0e-6,
        "actor_rollout_ref.actor.optim.lr_scheduler_type": "linear",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio": 0.20,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.kl_loss_coef": 0.0,
        "actor_rollout_ref.actor.entropy_coeff": 0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "actor_rollout_ref.actor.clip_ratio": 0.2,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 64,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.data_loader_seed": 43,
        "actor_rollout_ref.actor.fsdp_config.seed": 43,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "algorithm.adv_estimator": "grpo",
        "algorithm.norm_adv_by_std_in_grpo": False,
        "algorithm.use_kl_in_reward": False,
        "algorithm.kl_ctrl.kl_coef": 0.0,
        "+actor_rollout_ref.rollout.enable_sleep_mode": False,
    }

    def __init__(self, recipe: GrpoRecipe) -> None:
        self.recipe = recipe

    def validate(self) -> None:
        self.recipe.validate()
        mismatches = [
            f"{key}: got {self.recipe.values.get(key)!r}, expected {expected!r}"
            for key, expected in self.EXPECTED.items()
            if self.recipe.values.get(key) != expected
            or type(self.recipe.values.get(key)) is not type(expected)
        ]
        if mismatches:
            raise ValueError(
                "recipe does not match the full Math contract: "
                + "; ".join(mismatches)
            )
