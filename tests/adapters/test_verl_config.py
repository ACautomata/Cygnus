from pathlib import Path

import yaml

from cygnus.adapters.verl_config import GrpoRecipe

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_matches_the_paper_grpo_math_config():
    values = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml").values

    assert values["data.train_batch_size"] == 64
    assert values["trainer.total_training_steps"] == 234
    assert values["data.train_batch_size"] * values["actor_rollout_ref.rollout.n"] == 2048
    assert values["data.max_prompt_length"] == 1024
    assert values["data.max_response_length"] == 4096
    assert values["actor_rollout_ref.rollout.n"] == 32
    assert values["actor_rollout_ref.rollout.temperature"] == 0.7
    assert values["actor_rollout_ref.actor.optim.lr"] == 5e-6
    assert (
        values["actor_rollout_ref.actor.optim.lr_scheduler_type"] == "linear"
    )
    assert (
        values["actor_rollout_ref.actor.optim.lr_warmup_steps_ratio"] == 0.20
    )
    assert values["actor_rollout_ref.actor.use_kl_loss"] is False
    assert values["algorithm.use_kl_in_reward"] is False
    assert values["algorithm.adv_estimator"] == "grpo"
    assert values["algorithm.norm_adv_by_std_in_grpo"] is False
    assert values["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
    assert values["actor_rollout_ref.actor.clip_ratio"] == 0.2
    assert values["actor_rollout_ref.actor.ppo_mini_batch_size"] == 64
    assert values["actor_rollout_ref.actor.ppo_epochs"] == 1
    assert values["data.seed"] == 43
    assert values["actor_rollout_ref.rollout.seed"] == 43
    assert values["actor_rollout_ref.actor.strategy"] == "fsdp2"


def test_recipe_renders_hydra_override_arguments():
    recipe = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")

    overrides = recipe.overrides()

    assert "data.train_batch_size=64" in overrides
    assert "actor_rollout_ref.actor.optim.lr=5e-06" in overrides
    assert "actor_rollout_ref.actor.optim.lr_scheduler_type=linear" in overrides
    assert "actor_rollout_ref.actor.use_kl_loss=false" in overrides
    assert "+actor_rollout_ref.rollout.enable_sleep_mode=false" in overrides


def test_recipe_validation_names_the_missing_key(tmp_path):
    path = tmp_path / "grpo.yaml"
    path.write_text("data.train_batch_size: 64\n", encoding="utf-8")

    try:
        GrpoRecipe.load(path).validate()
    except ValueError as error:
        assert "actor_rollout_ref.rollout.n" in str(error)
    else:
        raise AssertionError("incomplete recipe was accepted")


def test_recipe_yaml_is_valid_yaml_mapping(tmp_path):
    payload = yaml.safe_load(
        (ROOT / "configs" / "verl" / "grpo.yaml").read_text(encoding="utf-8")
    )

    assert isinstance(payload, dict)
    assert payload["actor_rollout_ref.actor.strategy"] == "fsdp2"
