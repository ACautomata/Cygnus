"""The three algorithm presets share everything except loss and clipping.

The presets are verl recipes, not application code: GRPO is the paper recipe,
and DAPO / GSPO are that same recipe with a different policy loss, clipping
window, and (DAPO only) the overlong reward penalty. These tests read the
recipe files through the production loader.
"""

from pathlib import Path

import yaml

from cygnus.adapters.verl_config import GrpoRecipe

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "verl"
PRESET_NAMES = ("grpo", "dapo", "gspo")

# Keys allowed to differ between the presets. Everything else must be
# byte-for-byte the same so switching the algorithm changes one variable.
ALGORITHM_KEYS = frozenset(
    {
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.actor.loss_agg_mode",
        "actor_rollout_ref.actor.clip_ratio",
        "actor_rollout_ref.actor.clip_ratio_low",
        "actor_rollout_ref.actor.clip_ratio_high",
        "actor_rollout_ref.actor.clip_ratio_c",
        "+reward.reward_kwargs.overlong_buffer_cfg.enable",
        "+reward.reward_kwargs.overlong_buffer_cfg.len",
        "+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor",
        "+reward.reward_kwargs.overlong_buffer_cfg.log",
        "+reward.reward_kwargs.max_resp_len",
    }
)


class AlgorithmPresetsScenario:
    def load_preset(self, name):
        return GrpoRecipe.load(CONFIG_DIR / f"{name}.yaml")


scenario = AlgorithmPresetsScenario()


def test_each_preset_is_a_complete_recipe_that_renders_hydra_overrides():
    for name in PRESET_NAMES:
        recipe = scenario.load_preset(name)

        recipe.validate()

        overrides = recipe.overrides()
        assert f"data.seed={recipe.values['data.seed']}" in overrides
        assert any(
            override.startswith("actor_rollout_ref.actor.strategy=")
            for override in overrides
        )


def test_dapo_preset_uses_clip_higher_token_mean_and_overlong_penalty():
    values = scenario.load_preset("dapo").values

    assert values["actor_rollout_ref.actor.policy_loss.loss_mode"] == "vanilla"
    assert values["actor_rollout_ref.actor.clip_ratio_low"] == 0.2
    assert values["actor_rollout_ref.actor.clip_ratio_high"] == 0.28
    assert values["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
    assert values["+reward.reward_kwargs.overlong_buffer_cfg.enable"] is True
    assert values["+reward.reward_kwargs.overlong_buffer_cfg.len"] == 1024
    assert (
        values["+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor"]
        == 1.0
    )
    assert values["+reward.reward_kwargs.overlong_buffer_cfg.log"] is False
    assert values["+reward.reward_kwargs.max_resp_len"] == 4096


def test_gspo_preset_uses_sequence_loss_tight_clip_and_dual_clip():
    values = scenario.load_preset("gspo").values

    assert values["actor_rollout_ref.actor.policy_loss.loss_mode"] == "gspo"
    assert (
        values["actor_rollout_ref.actor.loss_agg_mode"]
        == "seq-mean-token-mean"
    )
    assert values["actor_rollout_ref.actor.clip_ratio_low"] == 3e-4
    assert values["actor_rollout_ref.actor.clip_ratio_high"] == 4e-4
    assert values["actor_rollout_ref.actor.clip_ratio_c"] == 10.0


def test_presets_differ_only_in_loss_clipping_and_dapo_overlong_penalty():
    values = {name: scenario.load_preset(name).values for name in PRESET_NAMES}
    shared_keys = set(values["grpo"]) - ALGORITHM_KEYS

    for name in PRESET_NAMES:
        recipe_keys = set(values[name]) - ALGORITHM_KEYS
        assert recipe_keys == shared_keys, (
            f"{name} preset changes shared keys: "
            f"missing={sorted(shared_keys - recipe_keys)} "
            f"extra={sorted(recipe_keys - shared_keys)}"
        )
        for key in shared_keys:
            assert values[name][key] == values["grpo"][key], (
                f"{name} preset differs from GRPO on shared key {key}"
            )


def test_presets_share_data_prompt_and_rollout_keys():
    values = {name: scenario.load_preset(name).values for name in PRESET_NAMES}
    shared_prefixes = (
        "data.",
        "actor_rollout_ref.rollout.",
        "actor_rollout_ref.model.",
    )

    shared = [
        key
        for key in values["grpo"]
        if key.startswith(shared_prefixes)
    ]
    assert "data.train_batch_size" in shared
    assert "actor_rollout_ref.rollout.temperature" in shared
    for key in shared:
        assert values["dapo"][key] == values["grpo"][key]
        assert values["gspo"][key] == values["grpo"][key]


def test_dapo_overlong_keys_render_as_hydra_additions():
    overrides = scenario.load_preset("dapo").overrides()

    assert "+reward.reward_kwargs.overlong_buffer_cfg.enable=true" in overrides
    assert "+reward.reward_kwargs.overlong_buffer_cfg.len=1024" in overrides
    assert "+reward.reward_kwargs.max_resp_len=4096" in overrides


def test_gspo_loss_mode_renders_as_a_plain_hydra_override():
    overrides = scenario.load_preset("gspo").overrides()

    assert "actor_rollout_ref.actor.policy_loss.loss_mode=gspo" in overrides


def test_algorithm_keys_are_exactly_the_loss_and_clipping_keys():
    values = {name: scenario.load_preset(name).values for name in PRESET_NAMES}
    keys_that_differ = {
        key
        for key in set().union(*(values[name] for name in PRESET_NAMES))
        if len({values[name].get(key, None) for name in PRESET_NAMES}) > 1
    }

    assert keys_that_differ <= ALGORITHM_KEYS
    assert "actor_rollout_ref.actor.policy_loss.loss_mode" in keys_that_differ
    assert "actor_rollout_ref.actor.clip_ratio_high" in keys_that_differ
    assert "data.train_batch_size" not in keys_that_differ
    assert "data.max_response_length" not in keys_that_differ


def test_preset_yaml_is_a_flat_scalar_mapping():
    for name in PRESET_NAMES:
        payload = yaml.safe_load(
            (CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        )

        assert isinstance(payload, dict)
        for key, value in payload.items():
            assert isinstance(value, (bool, int, float, str)), (
                f"{name}.yaml key {key!r} is not a scalar"
            )


def test_rubric_launcher_scales_the_overlong_buffer_for_smoke_runs():
    text = (
        ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
    ).read_text(encoding="utf-8")

    assert "OVERLONG_BUFFER_LEN=${OVERLONG_BUFFER_LEN:-}" in text
    assert (
        '"reward.reward_kwargs.max_resp_len=${MAX_RESPONSE_LEN}"' in text
    )
    assert (
        '"reward.reward_kwargs.overlong_buffer_cfg.len='
        '${OVERLONG_BUFFER_LEN}"' in text
    )
    assert '"${OVERLONG_ARGS[@]}"' in text
    assert "run_time_overlong_args" in text
