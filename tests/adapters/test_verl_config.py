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


def test_rubric_rlcr_preset_keeps_the_grpo_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    rubric_rlcr = GrpoRecipe.load(
        ROOT / "configs" / "verl" / "rubric-rlcr.yaml"
    )

    rubric_rlcr.validate()
    assert rubric_rlcr.values == grpo.values


def test_rlcr_preset_keeps_the_grpo_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    rlcr = GrpoRecipe.load(ROOT / "configs" / "verl" / "rlcr.yaml")

    rlcr.validate()
    assert rlcr.values == grpo.values


def test_rubric_rlcr_async_preset_keeps_the_shared_training_recipe():
    grpo = GrpoRecipe.load(ROOT / "configs" / "verl" / "grpo.yaml")
    asynchronous = GrpoRecipe.load(
        ROOT / "configs" / "verl" / "rubric-rlcr-async.yaml"
    )

    asynchronous.validate()
    assert {
        key: asynchronous.values[key] for key in grpo.values
    } == grpo.values


def test_rubric_rlcr_async_preset_switches_on_colocate_async_and_token_tis():
    values = GrpoRecipe.load(
        ROOT / "configs" / "verl" / "rubric-rlcr-async.yaml"
    ).values

    assert values["trainer.v1.trainer_mode"] == "colocate_async"
    assert values["trainer.v1.colocate_async.num_warmup_batches"] == 1
    assert values["trainer.v1.sampler.max_off_policy_threshold"] == 8
    assert values["algorithm.rollout_correction.rollout_is"] == "token"
    assert values["algorithm.rollout_correction.rollout_is_threshold"] == 2.0
    assert (
        values["algorithm.rollout_correction.rollout_is_batch_normalize"]
        is False
    )
    assert values["actor_rollout_ref.rollout.calculate_log_probs"] is True


def test_async_launcher_uses_the_custom_sampler_and_a_checkpoint_root():
    text = (
        ROOT / "scripts" / "launch_rubric_rlcr_async_cygnus.sh"
    ).read_text(encoding="utf-8")

    assert (
        "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/"
        "rubric-rlcr-async.yaml}" in text
    )
    assert (
        "trainer.v1.sampler.custom_sampler.path="
        '"${REPO_ROOT}/cygnus/adapters/deferred_sampling.py"' in text
    )
    assert (
        "trainer.v1.sampler.custom_sampler.name="
        "CygnusDeferredScoringReplayBuffer" in text
    )
    assert "CKPT_ROOT=${CKPT_ROOT:-${PROJECT_ROOT}/checkpoints}" in text
    assert 'CKPT_DIR="${CKPT_ROOT}/${RUN_NAME}"' in text
    assert "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}" in text
    assert "HEALTH_ENABLED=${HEALTH_ENABLED:-0}" in text
    assert "CYGNUS_DEFERRED_SCORING=" in text
    assert "default_agent_loop" not in text
    assert "agent_loop_config_path" not in text



def test_rubric_agent_loop_preset_configures_the_scoring_segment():
    payload = yaml.safe_load(
        (ROOT / "configs" / "verl" / "rubric_agent_loop.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert isinstance(payload, list)
    assert len(payload) == 1
    entry = payload[0]
    assert entry["name"] == "rubric_agent"
    assert (
        entry["_target_"]
        == "cygnus.adapters.rubric_agent_loop.RubricAgentLoop"
    )
    assert entry["scoring_max_tokens"] == 512
    assert entry["reask_max_tokens"] == 20


def test_rubric_launcher_wires_the_agent_loop_and_buffered_reward():
    text = (
        ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
    ).read_text(encoding="utf-8")

    assert (
        'actor_rollout_ref.rollout.agent.default_agent_loop='
        '"${DEFAULT_AGENT_LOOP}"' in text
    )
    assert (
        'actor_rollout_ref.rollout.agent.agent_loop_config_path='
        '"${AGENT_LOOP_CONFIG}"' in text
    )
    assert 'reward.num_workers="${REWARD_NUM_WORKERS}"' in text
    assert 'CYGNUS_ROLLOUT_N=\\"${ROLLOUT_N}\\"' in text
    assert 'CYGNUS_GROUP_TIMEOUT_S=\\"${GROUP_TIMEOUT_S}\\"' in text


def test_rlcr_launcher_uses_the_tabc_data_and_the_rollout_tag_source():
    text = (
        ROOT / "scripts" / "launch_rlcr_cygnus.sh"
    ).read_text(encoding="utf-8")

    assert "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-rollout_tag}" in text
    assert (
        "DATA_DIR=${DATA_DIR:-${PROJECT_ROOT}/data/big-math-digits-tabc}"
        in text
    )
    assert (
        "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rlcr.yaml}"
        in text
    )
    assert 'CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"' in text
    assert "default_agent_loop" not in text
    assert "agent_loop_config_path" not in text
    assert "REWARD_NUM_WORKERS" not in text


def test_three_launchers_share_one_reward_manager_and_differ_only_in_source():
    launchers = {
        "grpo": (
            ROOT / "scripts" / "launch_grpo_cygnus.sh"
        ).read_text(encoding="utf-8"),
        "rlcr": (
            ROOT / "scripts" / "launch_rlcr_cygnus.sh"
        ).read_text(encoding="utf-8"),
        "rubric-rlcr": (
            ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
        ).read_text(encoding="utf-8"),
    }
    expected_defaults = {
        "grpo": "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-none}",
        "rlcr": "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-rollout_tag}",
        "rubric-rlcr": (
            "CONFIDENCE_SOURCE=${CONFIDENCE_SOURCE:-scoring_segment}"
        ),
    }

    for name, text in launchers.items():
        assert "reward.reward_manager.source=importlib" in text
        assert "reward.reward_manager.name=VerlRewardManager" in text
        assert (
            'reward.reward_manager.module.path='
            '"${REPO_ROOT}/cygnus/adapters/verl_reward.py"' in text
        )
        assert expected_defaults[name] in text
        assert 'CYGNUS_CONFIDENCE_SOURCE="${CONFIDENCE_SOURCE}"' in text


def test_launchers_pin_the_repo_root_into_the_frozen_copy():
    for name in (
        "launch_grpo_dcu.sh",
        "launch_grpo_cygnus.sh",
        "launch_rlcr_cygnus.sh",
        "launch_rubric_rlcr_cygnus.sh",
        "launch_rubric_rlcr_async_cygnus.sh",
    ):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert (
            'sed -i "s|^REPO_ROOT=.*|REPO_ROOT=\\"${REPO_ROOT}\\"|" '
            '"${RUN_DIR}/launch.sh"' in text
        )


def test_rubric_launchers_budget_two_solve_segments_for_the_scoring_turn():
    for name in (
        "launch_rubric_rlcr_cygnus.sh",
        "launch_rubric_rlcr_async_cygnus.sh",
    ):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert (
            "MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 2 * "
            "MAX_RESPONSE_LEN + 1024))}" in text
        )


def test_dcu_launcher_writes_the_exit_code_artifact():
    text = (
        ROOT / "scripts" / "launch_grpo_dcu.sh"
    ).read_text(encoding="utf-8")

    assert (
        'trap \'status=$?; echo "${status}" > "${RUN_DIR}/exit_code"\' EXIT'
        in text
    )


def test_eval_replica_launcher_parameterizes_the_context_length():
    text = (
        ROOT / "scripts" / "serve_eval_replicas.sh"
    ).read_text(encoding="utf-8")

    assert "MAX_MODEL_LEN=${MAX_MODEL_LEN:-12288}" in text
    assert '--max-model-len "${MAX_MODEL_LEN}"' in text
